import json, numpy as np, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.edgecolor":"#8a8984",
 "axes.labelcolor":"#52514e","xtick.color":"#52514e","ytick.color":"#52514e",
 "axes.spines.top":False,"axes.spines.right":False})
INK,MUTED,GRID="#1f1f1e","#52514e","#e6e5e0"
PAL=["#2a78d6","#eb6834","#1baf7a","#eda100","#e87ba4","#008300"]
r=json.load(open(sys.argv[1])); out=sys.argv[2]; K=6
N=["Олон төрлийн, бага хэмжээний хэрэглээтэй","Цөөн төрлийн, гурил-мах давамгайлсан",
   "Мах, цагаан идээ давамгайлсан уламжлалт","Боловсруулсан хүнс, жимс түлхүү",
   "Олон төрлийн, их хэмжээний хэрэглээтэй","Үхрийн мах, талх түлхүү, хонины мах бага"]
W=["Олон төрлийн, бага\nхэмжээний хэрэглээтэй","Цөөн төрлийн, гурил-мах\nдавамгайлсан","Мах, цагаан идээ\nдавамгайлсан уламжлалт",
   "Боловсруулсан хүнс,\nжимс түлхүү","Олон төрлийн, их\nхэмжээний хэрэглээтэй","Үхрийн мах, талх түлхүү,\nхонины мах бага"]
LAB=[f"А{k+1} {N[k]}" for k in range(K)]; LABW=[f"А{k+1} {W[k]}" for k in range(K)]
yy=np.arange(K)
# 4.2
locs=["Нийслэл","Аймгийн төв","Сумын төв","Хөдөө"]
fig,ax=plt.subplots(figsize=(8.2,3.2))
for i,L in enumerate(locs):
    left=0
    for k in range(K):
        v=r["class_by_loc"][L][k][0]
        ax.barh(i,v,left=left,color=PAL[k],height=0.62,edgecolor="white",linewidth=1.5,label=LAB[k] if i==0 else None)
        if v>0.06: ax.text(left+v/2,i,f"{100*v:.0f}",ha="center",va="center",fontsize=7.5,color="white" if k in (0,5) else INK)
        left+=v
ax.set_yticks(range(4)); ax.set_yticklabels(locs); ax.invert_yaxis()
ax.set_xlim(0,1); ax.set_xticks([0,.25,.5,.75,1]); ax.set_xticklabels(["0","25","50","75","100%"])
ax.spines["left"].set_visible(False); ax.tick_params(axis="y",length=0)
fig.legend(ncol=3,fontsize=6.9,frameon=False,loc="lower center",bbox_to_anchor=(0.5,0.0),columnspacing=1.2,handlelength=1.6)
fig.subplots_adjust(left=0.115,right=0.97,top=0.97,bottom=0.30); fig.savefig(out+"/F4_2.png",dpi=220); plt.close(fig)
# 4.3
fig,ax=plt.subplots(1,2,figsize=(8.6,3.9),sharey=True)
c=np.array(r["cvd_std"])*100
ax[0].hlines(yy,c[:,1],c[:,2],color=MUTED,lw=1.4); ax[0].plot(c[:,0],yy,"o",color=PAL[0],ms=7,mec="white",mew=1.5)
ax[0].axvline(10.8,color=MUTED,ls="--",lw=0.8); ax[0].text(10.9,-0.75,"хүн амын дундаж 10.8%",fontsize=7,color=MUTED)
ax[0].set_xlabel("Зүрх судасны өвчнөөр тусламж авсан өрхийн\nстандартчилсан магадлал, % (95% постериор завсар)")
s=np.array(r["stamp_given_class"]); sm,se=s[:,0]*100,s[:,1]*100
ax[1].hlines(yy,np.maximum(sm-1.96*se,0),sm+1.96*se,color=MUTED,lw=1.4); ax[1].plot(sm,yy,"o",color=PAL[1],ms=7,mec="white",mew=1.5)
ax[1].axvline(r["stamp_overall"][0]*100,color=MUTED,ls="--",lw=0.8)
ax[1].text(r["stamp_overall"][0]*100+0.08,-0.75,f"дундаж {100*r['stamp_overall'][0]:.1f}%",fontsize=7,color=MUTED)
ax[1].set_xlabel("Хүнсний талон авдаг өрхийн хувь, %\n(95% итгэх завсар)")
ax[0].set_yticks(yy); ax[0].set_yticklabels(LABW); ax[0].invert_yaxis(); ax[0].set_ylim(K-0.4,-1.1)
for a in ax: a.grid(axis="x",color=GRID,lw=0.6); a.tick_params(axis="y",length=0); a.spines["left"].set_visible(False)
fig.tight_layout(); fig.savefig(out+"/F4_3.png",dpi=220); plt.close(fig)
# 4.5
fig,ax=plt.subplots(figsize=(7.4,3.8))
for area,col,off,nm in (("2024_urban","#86b6ef",-0.15,"2024"),("2025_urban","#1c5cab",0.15,"2025")):
    v=np.array(r["proj"][area]); mm,se=v[:,0]*100,v[:,1]*100
    ax.hlines(yy+off,mm-1.96*se,mm+1.96*se,color=MUTED,lw=1.2); ax.plot(mm,yy+off,"o",color=col,ms=7,mec="white",mew=1.2,label=nm)
ax.set_yticks(yy); ax.set_yticklabels(LABW); ax.invert_yaxis()
ax.set_xlabel("Хотын (нийслэл ба аймгийн төв) өрхүүдэд эзлэх хувь, % (95% итгэх завсар)")
ax.grid(axis="x",color=GRID,lw=0.6); ax.tick_params(axis="y",length=0); ax.spines["left"].set_visible(False)
ax.legend(frameon=False,fontsize=8,loc="lower right")
fig.tight_layout(); fig.savefig(out+"/F4_5.png",dpi=220); plt.close(fig)
