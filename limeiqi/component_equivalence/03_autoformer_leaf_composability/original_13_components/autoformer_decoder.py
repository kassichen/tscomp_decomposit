"""Autoformer decoder stack.

Source: layers/Autoformer_EncDec.py Decoder.forward and Autoformer.py decoder construction.
Input: x (B,L,d_model), cross (B,S,d_model), trend (B,L,c_out).
Output: seasonal_part and accumulated_trend, each (B,L,c_out).
No external adapter is used.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AutoformerDecoder(nn.Module):
    def __init__(self,d_layers,d_model,c_out,n_heads,d_ff=None,moving_avg=25,
                 dropout=0.1,activation='relu',factor=1,attention_dropout=0.1,**kwargs):
        super().__init__()
        self.layers=nn.ModuleList([
            _DecoderLayer(d_model,c_out,n_heads,d_ff,moving_avg,dropout,activation,factor,attention_dropout)
            for _ in range(d_layers)
        ])
        self.norm=_SeasonalLayerNorm(d_model)
        self.projection=nn.Linear(d_model,c_out,bias=True)

    def forward(self,x,cross,x_mask=None,cross_mask=None,trend=None):
        for layer in self.layers:
            x,residual_trend=layer(x,cross,x_mask,cross_mask)
            trend=trend+residual_trend
        x=self.norm(x)
        x=self.projection(x)
        return x,trend


class _DecoderLayer(nn.Module):
    def __init__(self,d_model,c_out,n_heads,d_ff,moving_avg,dropout,activation,factor,attention_dropout):
        super().__init__(); d_ff=d_ff or 4*d_model
        self.self_attention=_AutoCorrelationLayer(d_model,n_heads,factor,attention_dropout)
        self.cross_attention=_AutoCorrelationLayer(d_model,n_heads,factor,attention_dropout)
        self.conv1=nn.Conv1d(d_model,d_ff,1,bias=False); self.conv2=nn.Conv1d(d_ff,d_model,1,bias=False)
        self.decomp1=_SeriesDecomposition(moving_avg); self.decomp2=_SeriesDecomposition(moving_avg); self.decomp3=_SeriesDecomposition(moving_avg)
        self.dropout=nn.Dropout(dropout); self.projection=nn.Conv1d(d_model,c_out,3,stride=1,padding=1,padding_mode='circular',bias=False)
        self.activation=F.relu if activation=='relu' else F.gelu
    def forward(self,x,cross,x_mask=None,cross_mask=None):
        x=x+self.dropout(self.self_attention(x,x,x,x_mask)[0]); x,trend1=self.decomp1(x)
        x=x+self.dropout(self.cross_attention(x,cross,cross,cross_mask)[0]); x,trend2=self.decomp2(x)
        y=x; y=self.dropout(self.activation(self.conv1(y.transpose(-1,1)))); y=self.dropout(self.conv2(y).transpose(-1,1)); x,trend3=self.decomp3(x+y)
        residual=trend1+trend2+trend3; residual=self.projection(residual.permute(0,2,1)).transpose(1,2)
        return x,residual


class _AutoCorrelationLayer(nn.Module):
    def __init__(self,d_model,n_heads,factor,attention_dropout):
        super().__init__(); self.n_heads,self.factor=n_heads,factor
        self.query_projection=nn.Linear(d_model,d_model); self.key_projection=nn.Linear(d_model,d_model); self.value_projection=nn.Linear(d_model,d_model); self.out_projection=nn.Linear(d_model,d_model); self.dropout=nn.Dropout(attention_dropout)
    def forward(self,q,k,v,attn_mask=None):
        B,L,_=q.shape; _,S,_=k.shape; H=self.n_heads
        q=self.query_projection(q).view(B,L,H,-1); k=self.key_projection(k).view(B,S,H,-1); v=self.value_projection(v).view(B,S,H,-1)
        if L>S:
            z=torch.zeros_like(q[:,:(L-S),:]); k=torch.cat([k,z],1); v=torch.cat([v,z],1)
        else: k,v=k[:,:L],v[:,:L]
        qf=torch.fft.rfft(q.permute(0,2,3,1).contiguous(),dim=-1); kf=torch.fft.rfft(k.permute(0,2,3,1).contiguous(),dim=-1); corr=torch.fft.irfft(qf*torch.conj(kf),dim=-1)
        out=_train(v.permute(0,2,3,1).contiguous(),corr,self.factor) if self.training else _infer(v.permute(0,2,3,1).contiguous(),corr,self.factor)
        out=out.permute(0,3,1,2).contiguous().view(B,L,-1); return self.out_projection(out),None


def _train(values,corr,factor):
    h,c,n=values.shape[1:]; topk=max(1,int(factor*math.log(n))); mean=torch.mean(torch.mean(corr,dim=1),dim=1); idx=torch.topk(torch.mean(mean,dim=0),topk,dim=-1)[1]; weights=torch.stack([mean[:,idx[i]] for i in range(topk)],dim=-1); weights=torch.softmax(weights,dim=-1); result=torch.zeros_like(values).float()
    for i in range(topk): result+=torch.roll(values,-int(idx[i]),-1)*weights[:,i].view(-1,1,1,1)
    return result


def _infer(values,corr,factor):
    b,h,c,n=values.shape; topk=max(1,int(factor*math.log(n))); mean=torch.mean(torch.mean(corr,dim=1),dim=1); weights,delay=torch.topk(mean,topk,dim=-1); weights=torch.softmax(weights,dim=-1); repeated=values.repeat(1,1,1,2); init=torch.arange(n,device=values.device).view(1,1,1,n).repeat(b,h,c,1); result=torch.zeros_like(values).float()
    for i in range(topk): result+=torch.gather(repeated,-1,init+delay[:,i].view(b,1,1,1))*weights[:,i].view(b,1,1,1)
    return result


class _MovingAverage(nn.Module):
    def __init__(self,kernel_size):
        super().__init__(); self.kernel_size=kernel_size; self.avg=nn.AvgPool1d(kernel_size,stride=1,padding=0)
    def forward(self,x):
        front=x[:,0:1].repeat(1,(self.kernel_size-1)//2,1); end=x[:,-1:].repeat(1,(self.kernel_size-1)//2,1); return self.avg(torch.cat([front,x,end],1).permute(0,2,1)).permute(0,2,1)


class _SeriesDecomposition(nn.Module):
    def __init__(self,kernel_size):
        super().__init__(); self.moving_avg=_MovingAverage(kernel_size)
    def forward(self,x):
        mean=self.moving_avg(x); return x-mean,mean


class _SeasonalLayerNorm(nn.Module):
    def __init__(self,channels):
        super().__init__(); self.layernorm=nn.LayerNorm(channels)
    def forward(self,x):
        x_hat=self.layernorm(x); bias=torch.mean(x_hat,dim=1).unsqueeze(1).repeat(1,x.shape[1],1); return x_hat-bias
