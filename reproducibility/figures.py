"""Rebuild the seven figures from the accompanying records. Requires Matplotlib."""
from pathlib import Path
from collections import defaultdict
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import verify

OUT=Path(__file__).resolve().parent/'figures'
OUT.mkdir(exist_ok=True)
ink, teal, rust, mid = '#102c46','#007770','#b64016','#405c6e'
line, bg = '#d4deda','#fcfbf6'
mpl.rcParams.update({'font.family':'DejaVu Sans', 'text.color':ink, 'font.size':13,
                     'axes.facecolor':bg,'figure.facecolor':bg, 'axes.edgecolor':line,
                     'xtick.color':mid,'ytick.color':ink,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.bottom':False,
                     'axes.spines.left':False,'xtick.major.size':0,'ytick.major.size':0})


def canvas(index,title,sub,footer):
    f=plt.figure(figsize=(13.6,7.65),dpi=140)
    def text(x,y,s,sz,color=ink,bold=False,**kw):
        return f.text(x,y,s,fontsize=sz,color=color,weight='bold' if bold else 'normal',
                      va='center',**kw)
    text(.05,.939,'vLLM 0.35.0  /  REPRODUCIBILITY     +     TEMPERATURE 0',11,teal,True)
    text(.95,.939,'EXPERIMENTS      %02d / 07'%index,11,mid,True,ha='right')
    text(.05,.855,title,25,ink,True)
    text(.05,.788,sub,14,mid)
    for y in (.902,.108):
        f.add_artist(Line2D([.05,.95],[y,y],transform=f.transFigure,color=line,lw=1))
    text(.05,.062,footer,12,mid)
    return f,text


def save(f,name):
    f.savefig(OUT/(name+'.png'),dpi=140)
    plt.close(f)


def bar_area(f,pos,ticks,xlim):
    ax=f.add_axes(pos)
    ax.set_xlim(0,xlim)
    ax.set_xticks(ticks)
    ax.tick_params(axis='both',labelsize=12,pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis='x',lw=.9,color=line)
    ax.axvline(0,c=mid,lw=1.35)
    return ax


def audit():
    entries=verify.baseline()
    f,t=canvas(1,'The same answer can hide a different trace',
        'Prompts that matched across all five passes, out of 464 per model and engine.',
        'Full output includes capped runs. Answer bars include only prompts with five valid answers.    ·    gpt-oss')
    order=[('20','ollama'),('20','vllm'),('120','ollama'),('120','vllm')]
    t(.239,.695,'Entire output matched',15,ink,True)
    t(.631,.695,'Final letter matched',15,teal,True)
    for i,(x,color) in enumerate([(.239,ink),(.631,teal)]):
        a=bar_area(f,[x,.211,.311,.433],[0,232,464],500)
        a.set_ylim(3.48,-.48)
        a.set_yticks([])
        for j,k in enumerate(order):
            seq,n,ans=entries[k]
            val,den=(seq,464) if i==0 else (ans,n)
            if not i:
                t(.05,.211+.433*(3.48-j)/3.96,k[0]+'B  /  '+('llama-server' if k[1]=='ollama' else 'vLLM'),13,ink,True)
            a.barh(j,val,height=.6,color=color)
            a.text(val-14 if val else 10,j,f'{val} / {den}',ha='right' if val else 'left',
                   va='center',color='white' if val else rust,weight='bold',fontsize=14)
    save(f,'01-five-passes')


def controls(stable):
    f,t=canvas(2,'What did it take to repeat the first 128 tokens?',
        'A match requires exactly the same token IDs on every repeat of that prompt, width and request number.',
        'gpt-oss-120b  /  vLLM      ·      3 prompts × (2 + 4 + 8) positions = 42 comparisons. Each had 4 or 8 repeats.')
    a=bar_area(f,[.326,.223,.564,.47],[0,7,14,21,28,35,42],43)
    a.set_yticks(range(4),['Neither control','Expert order only','Batch & positions only','Both controls'])
    a.tick_params(axis='y',pad=14,labelsize=15)
    a.set_ylim(3.5,-.5)
    for i,mode in enumerate(verify.MODES):
        v=sum(stable[128,n,mode] for n in verify.WIDTHS)
        col=teal if i==3 else rust
        a.barh(i,v,height=.56,color=col)
        a.text(v-1 if v>30 else v+.7,i,f'{v} / 42',va='center',weight='bold',fontsize=16,
               ha='right' if v>30 else 'left',color='white' if v>30 else col)
    t(.326,.148,'Number of exact matches across repeats',12,mid)
    save(f,'02-controls')


def restart(eight):
    f,t=canvas(3,'Eight different traces. The same eight after restart.',
        'Eight copies of one prompt in a single batch. Every copy answered A. Each trace repeated in its own slot.',
        'gpt-oss-120b  /  vLLM      ·      Two rounds per server process. We compared every token ID, not just the lengths.')
    for boot,label,x,col in [('1','Before restart',.13,ink),('2','After restart',.59,teal)]:
        a=bar_area(f,[x,.201,.36,.45],[0,500,1000,1500],1620)
        t(x,.701,label+'   /   reasoning tokens',14,col,True)
        a.set_ylim(7.55,-.55)
        a.set_yticks(range(8),['Slot '+str(i+1) for i in range(8)])
        for r in eight:
            if r['server']!=boot or r['cycle']!='1':
                continue
            j=int(r['slot'])-1
            n=int(r['reasoning_tokens'])
            a.barh(j,n,height=.6,color=col)
            a.text(n+22,j,f'{n:,}',va='center',color=col,weight='bold')
    save(f,'03-restart')


def split():
    f,t=canvas(4,'All eight traces were distinct by token 59',
        'Numbers mark the first differing token. Branch lengths are not to scale.',
        'Payoff 4.50, eight requests. All 28 pairs split at the same positions in all four runs. Slots 2 and 6 split at token 29.')
    matrix={}
    for r in verify.rows('splits'):
        i,j=int(r['slot_a']),int(r['slot_b'])
        v=int(r['first_difference'])
        assert matrix.get((i,j),v)==v
        matrix[i,j]=matrix[j,i]=v
    # Space the split levels evenly so adjacent tokens 28 and 29 remain legible.
    # Only the drawing uses ranks; grouping and labels use the observed token positions.
    assert len(matrix)==56 and matrix[2,6]==29
    ranks=sorted(set(matrix.values()))
    xpos={v:3+52*i/(len(ranks)-1) for i,v in enumerate(ranks)}
    a=f.add_axes([.127,.164,.774,.495])
    a.set_xlim(-1,67)
    a.set_ylim(7.6,-.64)
    a.axis('off')
    y=iter(range(8))
    def branch(nodes):
        if len(nodes)==1:
            yy=next(y)
            a.text(62.3,yy,'Slot '+str(nodes[0]),va='center',fontsize=16,color=ink,weight='bold')
            return 61.5,yy
        s=min(matrix[i,j] for i in nodes for j in nodes if i!=j)
        parts=[]
        for i in nodes:
            for group in parts:
                if matrix[group[0],i]>s:
                    group.append(i)
                    break
            else:
                parts.append([i])
        kids=[branch(p) for p in parts]
        yy=(kids[0][1]+kids[-1][1])/2
        xx=xpos[s]
        a.plot([xx,xx],[kids[0][1],kids[-1][1]],lw=2.6,c=teal)
        for x,k in kids:
            a.plot([xx,x],[k,k],lw=2.6,c=teal)
        a.text(xx,yy,str(s),va='center',ha='center',fontsize=17,color=rust,weight='bold',
               bbox={'boxstyle':'round,pad=0.10','fc':bg,'ec':'none'})
        return xx,yy
    x,y0=branch(list(range(1,9)))
    assert x==xpos[2]
    a.plot([0,x],[y0,y0],c=ink,lw=2)
    a.text(-.4,y0,'Start',va='center',ha='right',weight='bold',color=mid)
    t(.126,.703,'Order of splits  →',14,rust,True)
    save(f,'04-branches')


def speed(rate):
    f,t=canvas(5,'Our two controls cost 4.95% at eight requests',
        'Generated tokens per second across simultaneous requests, with output fixed at 128 tokens per request.',
        '16 waves per bar, including admission time. Synchronized arrivals only. These are not timings for natural completions.')
    a=bar_area(f,[.205,.195,.69,.445],[0,200,400,600,800],940)
    a.set_yticks([0,1,2],['2 requests','4 requests','8 requests'])
    a.tick_params(axis='y',labelsize=14,pad=16)
    a.set_ylim(2.5,-.5)
    for m,dx,col,lab,xx in [('raw',-.175,ink,'Neither control',.205),('both',.175,teal,'Both controls',.48)]:
        t(xx,.694,'■  '+lab,14,col,True)
        for j,n in enumerate(verify.WIDTHS):
            v=rate[128,n,m]
            a.barh(j+dx,v,height=.296,color=col)
            a.text(v+11,j+dx,f'{v:.2f}',va='center',color=col,weight='bold')
    save(f,'05-throughput')


def official(rates,times,stops):
    f,t=canvas(6,'The cost of vLLM’s Batch Invariance option',
        'Total output tokens per second at 128 tokens per request. Higher is faster.',
        'gpt-oss-120b  /  vLLM 0.35.0     ·     16 timed runs per bar. Neither custom control was used here.')
    a=bar_area(f,[.202,.187,.69,.46],[0,200,400,600,800],920)
    a.set_yticks(range(4),['1 request','2 requests','4 requests','8 requests'])
    a.tick_params(axis='y',labelsize=14,pad=16)
    a.set_ylim(3.5,-.5)
    for run,d,col,x in [('off',-.18,ink,.202),('on',.18,teal,.55)]:
        t(x,.698,'■  Batch Invariance '+run.upper(),14,col,True)
        for j,n in enumerate((1,2,4,8)):
            v=rates[run,128,n]
            a.barh(j+d,v,height=.31,color=col)
            a.text(v+11,j+d,f'{v:.2f}',va='center',color=col,weight='bold')
    save(f,'06-batch-invariance')

    f,t=canvas(7,'How long until all eight replies came back?',
        'Mean seconds from the first send to the last reply. Shorter is faster.',
        '128 tokens: 16 groups per setting. Natural stops: 6 groups of identical prompts and 2 mixed groups per setting.')
    a=bar_area(f,[.318,.207,.582,.436],range(7),6.25)
    a.set_yticks(range(3),['128 tokens each','Full replies, same prompt','Full replies, two prompts'])
    a.tick_params(axis='y',labelsize=14,pad=13)
    a.set_ylim(2.5,-.5)
    for run,d,col,x in [('off',-.178,ink,.318),('on',.178,teal,.648)]:
        t(x,.696,'■  Batch Invariance '+run.upper(),14,col,True)
        for j,v in enumerate((times[run,128,8],stops[run,8],stops[run,'mixed'])):
            a.barh(j+d,v,height=.298,color=col)
            a.text(v+.08,j+d,f'{v:.3f} s',va='center',color=col,weight='bold',fontsize=14)
    save(f,'07-wait-for-eight')


if __name__=='__main__':
    stable,rate,prefixes=verify.batches()
    eight=verify.restart(prefixes)
    audit()
    controls(stable)
    restart(eight)
    split()
    speed(rate)
    official(*verify.invariance())
