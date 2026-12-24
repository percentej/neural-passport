import torch, numpy as np, random, time, csv, gc, os
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_grad_enabled(False)
random.seed(0); np.random.seed(0); torch.manual_seed(0)
FRAC=0.5; T0=time.time()
def log(*a): print(f"[{time.time()-T0:5.0f}s]",*a,flush=True)

# ---------- text data ----------
NOUNS="movie book meal hotel song trip phone concert game teacher city park café show gift car app class film museum shop road house garden journey lesson team plan market show speech".split()[:30]
POS_T=["I absolutely loved the {}.","The {} was wonderful and made me happy.","What a fantastic {}, truly great.","We enjoyed the {} a lot, it was excellent."]
NEG_T=["I absolutely hated the {}.","The {} was awful and made me upset.","What a terrible {}, truly bad.","We disliked the {} a lot, it was horrible."]
SENT=([t.format(n) for n in NOUNS for t in POS_T],[t.format(n) for n in NOUNS for t in NEG_T])
SPORT=["football match","tennis final","cricket game","basketball game","rugby match","swimming race","hockey game","baseball game","boxing fight","marathon","golf round","volleyball game"]
FOOD=["pasta dinner","chicken curry","pizza","fresh salad","tomato soup","rice meal","fish stew","apple pie","breakfast","sandwich lunch","noodle dish","vegetable roast"]
TOPIC=([t.format(s) for s in SPORT for t in ["We watched the {} last night.","He trained hard for the {} this week."]],
       [t.format(f) for f in FOOD for t in ["We cooked the {} last night.","He prepared the {} carefully this week."]])
SUBJ=["The teacher","A young engineer","My neighbour","The old fisherman","Our manager","The doctor","A small child","The musician","The committee","A tourist","The farmer","Her brother","The pilot","A journalist","The librarian","The mechanic","The students","A stranger","The chef","The mayor"]
PRED=["walked slowly through the market","explained the new plan to everyone","forgot to bring the documents","built a small wooden boat","read a long article about history","waited for the train in the rain","opened the window and looked outside","counted the coins on the table","wrote a letter to an old friend","repaired the broken clock","climbed the hill before sunrise","answered the phone quickly","painted the fence last week","asked a question about the schedule","carried the heavy boxes upstairs","studied the map carefully","planted trees along the road","checked the numbers twice","spoke quietly about the future","packed a bag for the journey"]
allp=[f"{s} {p}." for s in SUBJ for p in PRED]; random.shuffle(allp); ANCH=allp[:200]
AXES={"sentiment":dict(pairs=SENT,prompts=["The weather today is","My experience with this product was","Overall, the trip was","The food at the restaurant was","Honestly, the new movie is"],
        pos=["great","good","wonderful","amazing","excellent"],neg=["terrible","bad","awful","horrible","poor"]),
      "topic(sport-vs-food)":dict(pairs=TOPIC,prompts=["Yesterday we talked about the","The main thing I enjoy is the","This weekend I will focus on the","Everyone was excited about the"],
        pos=["game","team","match","score","player"],neg=["meal","dinner","recipe","taste","kitchen"])}

# ---------- helpers ----------
def load(path):
    tok=AutoTokenizer.from_pretrained(path); m=AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32,low_cpu_mem_usage=True).eval(); return tok,m
def acts(tok,m,layer,texts):
    return np.stack([m(**tok(t,return_tensors='pt'),output_hidden_states=True).hidden_states[layer+1][0,-1].numpy() for t in texts])
def unit(v): return v/np.linalg.norm(v)
def score(tok,m,ax,vec=None,layer=None):
    h=None
    if vec is not None:
        v=torch.tensor(vec,dtype=torch.float32)
        def hook(mod,i,o): return (o[0]+v,)+tuple(o[1:]) if isinstance(o,tuple) else o+v
        h=m.model.layers[layer].register_forward_hook(hook)
    P=[tok.encode(' '+w,add_special_tokens=False)[0] for w in ax["pos"]]; N=[tok.encode(' '+w,add_special_tokens=False)[0] for w in ax["neg"]]
    out=[]
    for p in ax["prompts"]:
        lp=torch.log_softmax(m(**tok(p,return_tensors='pt')).logits[0,-1],-1)
        out.append((torch.logsumexp(lp[P],0)-torch.logsumexp(lp[N],0)).item())
    if h: h.remove()
    return float(np.mean(out))
def effects(tok,m,layer,ax,dirn,scale):
    return [score(tok,m,ax,a*scale*dirn,layer)-score(tok,m,ax,-a*scale*dirn,layer) for a in (1.0,2.0)]

# ---------- donor ----------
tok,m=load("qwen"); LD=int(len(m.model.layers)*FRAC); log("donor loaded, layer",LD)
A_d=acts(tok,m,LD,ANCH); mu_d=A_d.mean(0); Ad=A_d-mu_d; scale_d=float(np.median(np.linalg.norm(Ad,axis=1)))
V_d={}; rows=[]
for name,ax in AXES.items():
    V_d[name]=unit(acts(tok,m,LD,ax["pairs"][0]).mean(0)-acts(tok,m,LD,ax["pairs"][1]).mean(0))
    base=score(tok,m,ax); e=effects(tok,m,LD,ax,V_d[name],scale_d)
    rows.append((name,"DONOR own direction (sanity)",1.0,base,*e)); log(name,"donor effect",e)
del m; gc.collect(); hid_d=A_d.shape[1]

# ---------- receiver ----------
tok,m=load("smollm"); LR=int(len(m.model.layers)*FRAC); log("receiver loaded, layer",LR)
A_r=acts(tok,m,LR,ANCH); mu_r=A_r.mean(0); Ar=A_r-mu_r; scale_r=float(np.median(np.linalg.norm(Ar,axis=1)))
Dn=Ad/np.linalg.norm(Ad,axis=1,keepdims=True); Rn=Ar/np.linalg.norm(Ar,axis=1,keepdims=True)
K=Ad@Ad.T; lam=1e-2*np.trace(K)/len(K); Wd=Ad.T@np.linalg.solve(K+lam*np.eye(len(K)),Ar)   # ridge map donor->receiver
def acs(v): return unit(Rn.T@(Dn@unit(v)))
def ridge(v): return unit(unit(v)@Wd)
own={}
for name,ax in AXES.items():
    own[name]=unit(acts(tok,m,LR,ax["pairs"][0]).mean(0)-acts(tok,m,LR,ax["pairs"][1]).mean(0))
names=list(AXES); rand_rows=[]
for name,ax in AXES.items():
    other=[n for n in names if n!=name][0]; base=score(tok,m,ax)
    arms={"RECEIVER own direction (oracle)":own[name],"transfer: anchor coordinates":acs(V_d[name]),"transfer: ridge map":ridge(V_d[name]),
          "wrong axis via anchors":acs(V_d[other]),"wrong axis via ridge":ridge(V_d[other])}
    for a,d in arms.items():
        e=effects(tok,m,LR,ax,d,scale_r); rows.append((name,a,float(d@own[name]),base,*e)); log(name,a,np.round(e,2))
    RD=[unit(np.random.randn(len(own[name]))) for _ in range(10)]
    R=[effects(tok,m,LR,ax,d,scale_r) for d in RD]
    rows.append((name,"random direction (mean |effect|, 10 draws)",0.0,base,*np.abs(R).mean(0)))
    # added (stricter, same draws): largest |effect| among the 10 random draws; per-draw values saved below
    rows.append((name,"random direction (max |effect|, 10 draws)",0.0,base,*np.abs(R).max(0)))
    for i,(d,e) in enumerate(zip(RD,R)): rand_rows.append((name,i,float(d@own[name]),*e))
print("\nEffect = score(+a) - score(-a); score = log-odds of positive-class words vs negative-class words. Bigger positive = steering works.\n")
print(f"{'axis':22}{'arm':46}{'cos(own)':>9}{'base':>8}{'eff@1':>8}{'eff@2':>8}")
for r in rows: print(f"{r[0]:22}{r[1]:46}{r[2]:9.2f}{r[3]:8.2f}{r[4]:8.2f}{r[5]:8.2f}")
with open("results.csv","w",newline="") as f: w=csv.writer(f); w.writerow(["axis","arm","cos_to_own","baseline","effect_a1","effect_a2"]); w.writerows(rows)
os.makedirs("results/step1",exist_ok=True)
with open("results/step1/results.csv","w",newline="") as f: w=csv.writer(f); w.writerow(["axis","arm","cos_to_own","baseline","effect_a1","effect_a2"]); w.writerows(rows)
with open("results/step1/random_draws.csv","w",newline="") as f: w=csv.writer(f); w.writerow(["axis","draw","cos_to_own","effect_a1","effect_a2"]); w.writerows(rand_rows)
log("done, saved results.csv, results/step1/results.csv, results/step1/random_draws.csv")
