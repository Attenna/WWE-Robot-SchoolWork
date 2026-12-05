"""Final audio experiment: PANNs dynamic 2/4/8-second prefixes.
Place in codes/ next to panns_svm_v1.py. No old files are modified.
Actual conditional GPU inference on held-out files; offline audio replay, not live capture.
"""
from __future__ import annotations
import argparse
from time import perf_counter
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.svm import SVC
import panns_svm_v1 as p

WINDOWS = (2, 4, 8)
REJECT = 'no_action'
EVENT_API = {'positive':'crowd_positive','negative':'crowd_negative',
             'neutral':'crowd_neutral', REJECT:REJECT}
CN = {**p.EVENT_CN, REJECT:'拒绝'}


def fit_pair(x, sound, event):
    a = SVC(kernel='linear', C=1.0, class_weight='balanced').fit(x, event)
    b = SVC(kernel='linear', C=1.0, class_weight='balanced').fit(x, sound)
    return a, b


def classify(pair, x):
    a, b = pair
    direct = a.predict(x)[0]
    mapped = p.SOUND_TO_EVENT[b.predict(x)[0]]
    return direct if direct == mapped else REJECT


def dynamic(predict):
    """Callback runs only for prefixes actually reached; never sees true label."""
    trace = []
    for seconds in WINDOWS:
        pred = predict(seconds)
        if pred not in EVENT_API:
            raise ValueError(f'Invalid event: {pred}')
        trace.append((seconds, pred))
        if pred != REJECT:
            break
    return trace[-1][1], trace


def scores(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    c = int(np.sum(y == pred))
    r = int(np.sum(pred == REJECT))
    w = len(y) - c - r
    return c, w, r


def summarize(label, y, pred):
    c,w,r = scores(y,pred)
    n = len(y); accepted = c+w
    acc = f'{c/accepted:.1%}' if accepted else 'N/A'
    print(f'{label:<24} 正确={c:2d} 误判={w:2d} 拒绝={r:2d} '
          f'覆盖率={accepted/n:.1%} 接受符合率={acc} 有效正确率={c/n:.1%}')


def self_test():
    for values, expected, count in [
        (['positive'], 'positive', 1),
        ([REJECT,'negative'], 'negative', 2),
        ([REJECT,REJECT,'neutral'], 'neutral', 3),
        ([REJECT,REJECT,REJECT], REJECT, 3),
    ]:
        seen=[]
        def predict(s):
            seen.append(s)
            return values[len(seen)-1]
        out, trace = dynamic(predict)
        assert out == expected and seen == list(WINDOWS[:count]) and len(trace)==count
    rng=np.random.default_rng(3)
    sound=np.array(['cheering']*6+['applause']*5+['booing']*5+['crowd']*5)
    event=np.array([p.SOUND_TO_EVENT[s] for s in sound])
    groups=np.arange(21); groups[10]=groups[7]
    x=rng.normal(size=(21,32)); x/=np.linalg.norm(x,axis=1,keepdims=True)
    seen=np.zeros(21,dtype=int); folds=0
    for tr,te in LeaveOneGroupOut().split(x,event,groups):
        assert not set(groups[tr]) & set(groups[te])
        pair=fit_pair(x[tr],sound[tr],event[tr]); folds+=1
        for i in te:
            out,trace=dynamic(lambda s:classify(pair,x[i:i+1]))
            assert out in EVENT_API and len(trace) in (1,2,3)
            seen[i]+=1
    assert folds==20 and np.all(seen==1)
    assert scores(['positive','negative','neutral'], ['positive','positive',REJECT])==(1,1,1)
    print('SELF-TEST OK: 20 folds, grouping, dual SVM, conditional early exit, metrics, API labels.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    args=parser.parse_args()
    if args.self_test:
        self_test(); return
    import torch
    import librosa
    from panns_inference import AudioTagging
    start=perf_counter()
    rows,missing=p.collect_audio()
    groups=np.array([r['group'] for r in rows]); n=len(rows)
    if missing or n!=21 or len(set(groups))!=20:
        raise ValueError(f'Expected 21 files / 20 known groups; missing={missing}')
    sound=np.array([r['sound'] for r in rows]); y=np.array([r['event'] for r in rows])
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    for f in (p.CHECKPOINT,p.LABEL_CSV):
        if not f.is_file(): raise FileNotFoundError(f)
    dev=torch.device('cuda:0')
    print('Ensemble V3 | PANNs dynamic prefixes | final experiment',flush=True)
    print('21 files / 20 source groups | 2 -> 4 -> 8 seconds | dual SVM agreement')
    print('GPU:',torch.cuda.get_device_name(dev))
    torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
    t=perf_counter()
    model=AudioTagging(checkpoint_path=str(p.CHECKPOINT),device='cuda')
    torch.cuda.synchronize(dev)
    if not str(model.device).startswith('cuda'): raise RuntimeError('PANNs not on GPU')
    print(f'Model loaded once: {perf_counter()-t:.3f}s',flush=True)

    def embed(row, seconds):
        t=perf_counter()
        audio,_=librosa.load(str(row['path']),sr=p.SAMPLE_RATE,mono=True,duration=float(seconds))
        audio=np.asarray(audio,dtype=np.float32)
        if not audio.size or not np.isfinite(audio).all(): raise ValueError(row['path'])
        decode=perf_counter()-t
        torch.cuda.synchronize(dev); t=perf_counter()
        with torch.inference_mode():
            _,e=model.inference(audio[None,:])
        torch.cuda.synchronize(dev); inference=perf_counter()-t
        if np.shape(e)!=(1,2048): raise ValueError(f'Unexpected embedding {np.shape(e)}')
        x=np.asarray(e,dtype=np.float64); norm=np.linalg.norm(x)
        if not np.isfinite(x).all() or norm<=1e-12: raise ValueError('Invalid embedding')
        return x/norm,decode,inference,len(audio)/p.SAMPLE_RATE

    print('\n[1/3] Precompute frozen encoder features for training and fixed-window baselines.',flush=True)
    cached={}
    for s in WINDOWS:
        t=perf_counter()
        cached[s]=np.concatenate([embed(row,s)[0] for row in rows],axis=0)
        print(f'  {s}s: {cached[s].shape} | {perf_counter()-t:.3f}s',flush=True)
    # Frozen encoder cache contains no label-fitting. Held-out rows never enter SVM training.
    print('\n[2/3] Train window-specific SVMs inside each LOGO fold; replay held-out audio.',flush=True)
    fixed={s:np.empty(n,dtype=object) for s in WINDOWS}
    output=np.empty(n,dtype=object); seen=np.zeros(n,dtype=int)
    records={}; folds=0
    torch.cuda.reset_peak_memory_stats(dev)
    for tr,te in LeaveOneGroupOut().split(cached[2],y,groups):
        assert not set(groups[tr]) & set(groups[te]); folds+=1
        pairs={s:fit_pair(cached[s][tr],sound[tr],y[tr]) for s in WINDOWS}
        for i in te:
            for s in WINDOWS:
                fixed[s][i]=classify(pairs[s],cached[s][i:i+1])
            times=[]; lengths=[]
            def predict(s):
                # Actual conditional forward; never reads the held-out feature cache or true label.
                x,d,f,duration=embed(rows[i],s)
                t=perf_counter(); pred=classify(pairs[s],x); svm=perf_counter()-t
                times.append((d,f,svm)); lengths.append(duration)
                return pred
            t=perf_counter(); pred,trace=dynamic(predict); elapsed=perf_counter()-t
            output[i]=pred; seen[i]+=1
            records[i]=(trace,times,elapsed,lengths)
            print(f'  {rows[i]["path"].name:<22} '
                  + ' -> '.join(f'{s}s:{CN[e]}' for s,e in trace)
                  + f' | {EVENT_API[pred]} | {elapsed*1000:.1f}ms',flush=True)
    assert folds==20 and np.all(seen==1)
    print('\n[3/3] Final results: same held-out groups, no extra threshold')
    for s in WINDOWS: summarize(f'Fixed {s}s',y,fixed[s])
    summarize('Dynamic 2/4/8s',y,output)
    exits=np.array([records[i][0][-1][0] for i in range(n)])
    counts=np.array([len(records[i][0]) for i in range(n)])
    elapsed=np.array([records[i][2] for i in range(n)])
    components=np.array([t for i in range(n) for t in records[i][1]])
    actual_lengths=np.array([records[i][3][-1] for i in range(n)])
    print('\nExit / actual conditional inference statistics:')
    for s in WINDOWS:
        mask=exits==s
        print(f'  {s}s exit: {int(mask.sum())} files | correct/wrong/reject={scores(y[mask],output[mask])}')
    print(f'  Actual held-out encoder calls: {counts.sum()} | mean={counts.mean():.3f}')
    print(f'  Compared with always evaluating all 3 prefixes: {n*3} calls, '
          f'{1-counts.sum()/(n*3):.1%} fewer calls (not compute or time savings).')
    print(f'  Mean nominal exit window: {exits.mean():.3f}s; mean final available audio: {actual_lengths.mean():.3f}s')
    print(f'  Offline test processing median={np.median(elapsed)*1000:.2f}ms; mean={elapsed.mean()*1000:.2f}ms; p95={np.percentile(elapsed,95)*1000:.2f}ms')
    print(f'  Actual test calls median decode={np.median(components[:,0])*1000:.2f}ms; '
          f'PANNs interface={np.median(components[:,1])*1000:.2f}ms; SVM pair={np.median(components[:,2])*1000:.2f}ms')
    print(f'  Test-phase PyTorch allocated peak={torch.cuda.max_memory_allocated(dev)/2**20:.1f} MiB; '
          f'reserved peak={torch.cuda.max_memory_reserved(dev)/2**20:.1f} MiB')
    mismatches=sum(pred!=fixed[s][i] for i in range(n) for s,pred in records[i][0])
    print(f'  Replay vs cached prediction mismatches on reached prefixes: {mismatches}')
    print('\nPer-class dynamic results:')
    for e in p.EVENT_LABELS:
        m=y==e; print(f'  {CN[e]}: {scores(y[m],output[m])}')
    print('\nLimitations: exploratory reused 21 files; other source independence unverified.')
    print('Window-specific classifiers are fitted within each fold; no final model exported.')
    print('Actual conditional inference is measured on offline files, excluding training/model load.')
    print('Nominal window time is not live response latency; no live microphone or MuJoCo concurrency test.')
    print('Training cache extraction runs all prefixes; only held-out replay uses early exit.')
    print('No old scripts, audio or weights were modified.')
    print(f'Total experiment time: {perf_counter()-start:.3f}s')

if __name__=='__main__':
    main()
