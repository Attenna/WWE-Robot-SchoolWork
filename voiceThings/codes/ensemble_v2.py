"""Ensemble V2: 短窗口、级联判断及拒绝阈值对照。
放在 codes/，复用 ensemble_v1.py 和三个单模型脚本；不修改旧文件或写出模型。
默认比较 2/4/8 秒音频；--windows 8 可仅跑8秒，--self-test 不加载模型。
级联为离线模拟：先预计算全部特征，按测试样本的预测模拟调用，不实际跳过 GPU 推理。
"""
from __future__ import annotations
import argparse
from itertools import combinations
from time import perf_counter
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.svm import SVC
import ensemble_v1 as v1

MODELS = v1.MODELS
EVENTS = v1.EVENTS
REJECT = v1.REJECT
CN = v1.CN
THRESHOLDS = (0.0, 0.05, 0.10, 0.20)
MAP = v1.clap.SOUND_TO_EVENT


def extract_window(rows, seconds):
    # 仅更改当前进程中的模块变量；执行完成恢复，不改旧文件。
    modules = (v1.clap, v1.panns, v1.beats)
    originals = [m.WINDOW_SECONDS for m in modules]
    try:
        for m in modules:
            m.WINDOW_SECONDS = float(seconds)
        return v1.extract_all(rows, clap_cpu=False)
    finally:
        for m, old in zip(modules, originals):
            m.WINDOW_SECONDS = old


def predict_with_margin(svm, x, mapping):
    """最小跨事件 OVO 有符号几何距离。正值表示支持预测的事件。
    四分类只比较不同事件的对手；同属正面的欢呼/掌声不构成冲突。
    不是概率，也不保证在不同编码器/类别间可直接校准。
    """
    labels = svm.predict(x)
    decisions = svm.decision_function(x)
    classes = list(svm.classes_)
    pairs = list(combinations(classes, 2))
    # 多分类 SVC OVO: 正值支持 pair[0]；除以线性超平面法向量范数。
    norms = np.linalg.norm(svm.coef_, axis=1)
    if decisions.shape != (len(x), len(pairs)) or np.any(norms <= 1e-12):
        raise ValueError('OVO decision shape/norm invalid')
    distances = decisions / norms[None, :]
    margins = []
    for i, label in enumerate(labels):
        evidence = []
        for k, (a, b) in enumerate(pairs):
            if label == a and mapping[a] != mapping[b]:
                evidence.append(distances[i, k])
            elif label == b and mapping[a] != mapping[b]:
                evidence.append(-distances[i, k])
        if not evidence:
            raise ValueError('No opposing event for margin')
        margins.append(min(evidence))
    return np.array([mapping[z] for z in labels], dtype=object), np.array(margins)


def evaluate_encoder(x, y_sound, y, groups):
    n = len(y)
    preds = [np.empty(n, dtype=object), np.empty(n, dtype=object)]
    margins = [np.full(n, np.nan), np.full(n, np.nan)]
    seen = np.zeros(n, dtype=int)
    for train, test in LeaveOneGroupOut().split(x, y, groups):
        assert not set(groups[train]) & set(groups[test])
        for j, (labels, mapping) in enumerate(((y, {e:e for e in EVENTS}), (y_sound, MAP))):
            if set(labels[train]) != set(labels):
                raise ValueError('某折训练集缺少类别')
            svm = SVC(kernel='linear', C=1.0, class_weight='balanced', decision_function_shape='ovo')
            svm.fit(x[train], labels[train])
            preds[j][test], margins[j][test] = predict_with_margin(svm, x[test], mapping)
        seen[test] += 1
    assert np.all(seen == 1) and all(np.isfinite(a).all() for a in margins)
    return preds[0], preds[1], margins[0], margins[1]


def internal(result, threshold=None):
    a, b, ma, mb = result
    accepted = a == b
    if threshold is not None:
        accepted &= (ma >= threshold) & (mb >= threshold)
    return np.where(accepted, a, REJECT)


def cascade(primary, aux1, aux2):
    """PANNs 接受则直接输出；否则两辅助编码器均明确且一致才输出。"""
    fallback = primary == REJECT
    aux = v1.vote([aux1, aux2], 2)
    out = np.where(fallback, aux, primary)
    calls = 1 + 2 * fallback.astype(int)
    return out, calls


def strategies(result):
    n = len(result['PANNs'][0])
    one = np.ones(n, dtype=int)
    three = one * 3
    out = {}
    for name in MODELS:
        a,b,_,_ = result[name]
        out[name+'/3类'] = (a, one)
        out[name+'/4类映射'] = (b, one)
    out['三编码器多数票/3类'] = (v1.vote([result[m][0] for m in MODELS],2), three)
    out['三编码器全票/3类'] = (v1.vote([result[m][0] for m in MODELS],3), three)
    # None 复现 V1 无距离门槛；非负阈值是新增实验条件。
    for threshold in (None, *THRESHOLDS):
        tag = '无距离阈值' if threshold is None else f'd>={threshold:.2f}'
        p, c, b = (internal(result[m], threshold) for m in ('PANNs','CLAP','BEATs'))
        out[f'PANNs双策略/{tag}'] = (p, one)
        out[f'级联/{tag}'] = cascade(p,c,b)
        out[f'全运行双策略多数票/{tag}'] = (v1.vote([p,c,b],2), three)
    return out


def summary(y, pred, calls):
    c,w,r = v1.metrics(y,pred)
    n=len(y); a=c+w
    return c,w,r,a/n,c/a if a else None,c/n,int(calls.sum()),float(calls.mean())


def report(seconds, rows, y, results, diagnostics):
    print('\n'+'='*100)
    print(f'{seconds:g} 秒窗口：留组预测与级联模拟结果')
    print('接受符合率=正确/接受；有效正确率=正确/全部；调用数为模拟编码器前向次数，不是实测时延。')
    print(f"{'方案':<38} {'正确':>4} {'误判':>4} {'拒绝':>4} {'覆盖':>8} {'接受符合':>9} {'有效正确':>9} {'总调用':>6} {'均调用':>7}")
    stats={}
    for name,(pred,calls) in results.items():
        c,w,r,cov,acc,eff,total,mean=summary(y,pred,calls)
        accs='N/A' if acc is None else f'{acc:.1%}'
        print(f'{name:<38} {c:4d} {w:4d} {r:4d} {cov:8.1%} {accs:>9} {eff:9.1%} {total:6d} {mean:7.2f}')
        stats[name]=(c,w,r,cov,acc,eff,total,mean)
    print('\n逐条诊断：PANNs 三/四类事件、各自距离、级联结果与调用数（不设距离阈值）')
    p3,p4,m3,m4=diagnostics['PANNs']
    pred,calls=results['级联/无距离阈值']
    for i,row in enumerate(rows):
        print(f"{row['path'].name:<22} 实际={CN[y[i]]} P3={CN[p3[i]]}({m3[i]:+.3f}) P4={CN[p4[i]]}({m4[i]:+.3f}) 级联={CN[pred[i]]} 调用={calls[i]}")
    print('\n关键方案逐类统计（正确/误判/拒绝）')
    for name in ('PANNs/3类','PANNs双策略/无距离阈值','级联/无距离阈值','级联/d>=0.10'):
        pred,_=results[name]
        print(name, ' | '.join(f'{CN[e]} {v1.metrics(y[y==e],pred[y==e])}' for e in EVENTS))
    return stats


def self_test():
    rng=np.random.default_rng(12)
    y_sound=np.array(['cheering']*6+['applause']*5+['booing']*5+['crowd']*5,dtype=object)
    y=np.array([MAP[s] for s in y_sound],dtype=object)
    groups=np.arange(21).astype(object); groups[10]=groups[7]
    data={m:v1.normalize_rows(rng.normal(size=(21,d))) for m,d in zip(MODELS,v1.DIMS)}
    results=strategies({m:evaluate_encoder(data[m],y_sound,y,groups) for m in MODELS})
    assert len(results)==23
    for pred,calls in results.values():
        assert len(pred)==21 and set(pred)<=set(EVENTS)|{REJECT}
        assert sum(v1.metrics(y,pred))==21 and set(calls)<={1,3}
    p=np.array(['positive',REJECT,REJECT,REJECT],dtype=object)
    a=np.array(['negative','negative','positive',REJECT],dtype=object)
    b=np.array(['negative','negative','neutral','negative'],dtype=object)
    out,calls=cascade(p,a,b)
    assert list(out)==['positive','negative',REJECT,REJECT] and list(calls)==[1,3,3,3]
    # 检查 sklearn OVO 符号约定：三类可分点应获得正距离。
    x=np.array([[2,0],[2,0.1],[-2,0],[-2,0.1],[0,2],[0,2.1]])
    labels=np.array(['positive']*2+['negative']*2+['neutral']*2)
    svm=SVC(kernel='linear',decision_function_shape='ovo').fit(x,labels)
    pred,margin=predict_with_margin(svm,x,{e:e for e in EVENTS})
    assert np.array_equal(pred,labels) and np.all(margin>0)
    print('SELF-TEST OK: 20 folds, 23 strategies, OVO distances, cascade routing and call counts.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows',nargs='+',type=int,choices=[2,4,8],default=[2,4,8])
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        self_test(); return
    start=perf_counter()
    print('Ensemble V2 | PANNs优先级联 / OVO距离拒绝 / 2-4-8秒对照')
    v1.validate_environment()
    rows=v1.collect()
    y_sound=np.array([r['sound'] for r in rows],dtype=object)
    y=np.array([r['event'] for r in rows],dtype=object)
    groups=np.array([r['group'] for r in rows],dtype=object)
    if len(set(groups))!=20: raise ValueError('预期20个已知来源组')
    all_stats={}
    for seconds in dict.fromkeys(args.windows):
        print('\n'+'#'*90+f'\n音频窗口：前 {seconds} 秒（较短原始音频保留真实长度，各模型使用自身预处理）',flush=True)
        t0=perf_counter()
        features=extract_window(rows,seconds)
        print(f'本窗口三个编码器完整离线提取耗时：{perf_counter()-t0:.3f}s')
        diagnostics={m:evaluate_encoder(features[m],y_sound,y,groups) for m in MODELS}
        results=strategies(diagnostics)
        all_stats[seconds]=report(seconds,rows,y,results,diagnostics)
    print('\n'+'='*90+'\n跨窗口汇总：正确/误判/拒绝 | 模拟平均编码器调用数')
    for name in ('PANNs/3类','PANNs双策略/无距离阈值','级联/无距离阈值','级联/d>=0.05','级联/d>=0.10','级联/d>=0.20'):
        print(name)
        for seconds,stats in all_stats.items():
            c,w,r,_,_,_,_,mean=stats[name]
            print(f'  {seconds}s: {c}/{w}/{r} | {mean:.2f} 次')
    print('\n注意：各窗口分别训练并评估，不能直接视为同一已部署分类器的动态窗口性能。')
    print('距离阈值是预设探索值，不是已校准置信度；同一批素材已反复调试，需独立录音验证。')
    print('级联调用数根据留组预测模拟，实际仍预计算全部模型，不代表实测节省时间或显存。')
    print('输入为离线音频前缀，未测量实时采集、滑窗与 MuJoCo 并发延迟。')
    print(f'总耗时：{perf_counter()-start:.3f}s')

if __name__=='__main__':
    main()
