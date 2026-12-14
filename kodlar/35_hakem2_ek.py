"""35 - İkinci hakem örneğinde ek kontroller (KESİN okuma): tur 4 / tur 3 farkı, masada kararı verilmiş
piksellere düşen noktalar, tabaka başına cevapsızlar, karışıklık tablosu. Yalnızca ekrana yazar.
Proje kökünden çalıştır: python kodlar/35_hakem2_ek.py
"""
import os
os.environ["HAKEM_AD"] = "hakem2"
import importlib.util,numpy as np
sp=importlib.util.spec_from_file_location("hd","kodlar/29_hakem_dogruluk.py"); hd=importlib.util.module_from_spec(sp); sp.loader.exec_module(hd)
S,nok,k=hd.S,hd.nok,hd.k; r=np.array([p["r"] for p in nok]); c=np.array([p["c"] for p in nok]); H=np.arange(480)
hz="veri/hazir26/"; t4=np.load(hz+"t26_tur4_tahmin.npy")[r,c]; t3=np.load(hz+"t26_tur3_tahmin.npy")[r,c]; od=np.load(hz+"odak_tur4.npy")[r,c]
lk=np.load(hz+"t26_tur3_ciplak_lekeler.npy")[r,c]
ref=hd.referans(False); wc=hd.haritalar["worldcover"]
print("harita ayni mi",(t4==hd.haritalar["tur4"]).all(),"tabakalar",{S[h]:round(w,4) for h,w in hd.Wh.items()})
for ad,m in (("tur4",t4),("tur3",t3),("wc",wc)):
    oa,ua,pa,al=hd.tahmin(ref,m,H); print(ad,round(oa,3),"UA",dict(zip(S,ua.round(2))),"PA",dict(zip(S,pa.round(2))))
g=[np.flatnonzero(hd.tab==h) for h in hd.Wh]; rng=np.random.default_rng(11); f=[]
for _ in range(2000):
    i=np.concatenate([rng.choice(x,x.size) for x in g]); f.append(hd.tahmin(ref,t4,i)[0]-hd.tahmin(ref,t3,i)[0])
print("tur4-tur3 %95",np.percentile(f,[2.5,97.5]).round(3))
print("masada karari verilmis piksele dusen",od.sum(),"ciplak masasi lekesinde",(lk>0).sum())
v=np.array([x is not None for x in ref]); d=np.array([x is not None and t4[i] in x for i,x in enumerate(ref)])
print("  odakta gecerli",(v&od).sum(),"dogru",(d&od).sum(),"| cip lekesinde",(v&(lk>0)).sum(),(d&(lk>0)).sum())
r2=[None if od[i] or lk[i]>0 else x for i,x in enumerate(ref)]
for ad,m in (("tur4",t4),("wc",wc)): print("masa noktalari haric",ad,round(hd.tahmin(r2,m,H)[0],3), "ciplak UA",round(hd.tahmin(r2,m,H)[1][5],2))
print("tabaka basina: gecerli / not / emin degil"); 
for h in range(8):
    q=[k[p["id"]]["karar"] for p in nok if p["tabaka"]==h]; print("  ",S[h],q.count("sinif"),q.count("not"),q.count("emin_degil"))
# en kotu/iyi durum: cevapsizlar hep yanlis / hep dogru
for ad,m in (("tur4",t4),("wc",wc)):
    print("cevapsizlar hep yanlis sayilsa",ad,round(hd.tahmin([x or {99} for x in ref],m,H)[0],3))
print("karisiklik satir=harita sutun=hakem"); M=np.zeros((8,8),int)
for i,x in enumerate(ref):
    if x: M[t4[i],min(x)]+=1
print("            "+" ".join(s[:5].rjust(5) for s in S)); [print(S[i].ljust(12)+" ".join(str(q).rjust(5) for q in M[i])) for i in range(8)]
