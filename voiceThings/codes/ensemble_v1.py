"""三编码器集成实验 V1：决策级、特征级融合与拒绝判断。

放置在 codes/，与 clap_svm_v3.py、panns_svm_v1.py、beats_svm_v1.py 同级。
运行：.venv/Scripts/python.exe codes/ensemble_v1.py
可选 --clap-cpu：复用原 CLAP V3 的 CPU 特征提取方式作基线回归。
可选 --self-test：仅测试合成特征和投票逻辑，不加载音频模型。
全部模型本地加载；依次提取特征，释放上一模型再加载下一模型。
不写入训练模型、结果或音频，不修改任何已有脚本。
"""
from __future__ import annotations

import argparse
import gc
import itertools
from collections import Counter
from time import perf_counter

import numpy as np

import clap_svm_v3 as clap
import panns_svm_v1 as panns
import beats_svm_v1 as beats

MODELS = ("CLAP", "PANNs", "BEATs")
DIMS = (512, 2048, 768)
EVENTS = tuple(clap.EVENT_LABELS)
REJECT = "no_action"
CN = {**clap.EVENT_CN, REJECT: "拒绝"}


def normalize_rows(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("特征矩阵异常")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("存在无效特征向量")
    return x / norms


def extract_clap_gpu(rows):
    """保留 CLAP V3 预处理、音频特征和 L2 归一化；改为 CUDA 前向。"""
    import librosa
    import torch
    from transformers import ClapModel, ClapProcessor

    device = torch.device("cuda:0")
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = perf_counter()
    processor = ClapProcessor.from_pretrained(str(clap.MODEL_DIR), local_files_only=True)
    model = ClapModel.from_pretrained(str(clap.MODEL_DIR), local_files_only=True).to(device).eval()
    torch.cuda.synchronize(device)
    load = perf_counter() - t0
    print(f"CLAP 加载：{load:.3f}s | device={device}", flush=True)
    vectors, times, decodes = [], [], []
    for i, row in enumerate(rows, 1):
        t0 = perf_counter()
        audio, _ = librosa.load(str(row['path']), sr=clap.SAMPLE_RATE,
                                mono=True, duration=clap.WINDOW_SECONDS)
        if audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError(f"音频异常：{row['path'].name}")
        decodes.append(per_counter_elapsed(t0))
        torch.cuda.synchronize(device)
        t0 = perf_counter()
        inputs = processor(audio=audio, sampling_rate=clap.SAMPLE_RATE,
                           return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            encoded = model.get_audio_features(**inputs)
            # 项目当前 transformers 的返回值为 Tensor；兼容带投影向量的输出对象。
            if not isinstance(encoded, torch.Tensor):
                encoded = getattr(encoded, "audio_embeds", None)
                if encoded is None:
                    raise TypeError("无法识别 CLAP get_audio_features 返回值")
            vector = encoded[0].detach().cpu().numpy()
        torch.cuda.synchronize(device)
        elapsed = perf_counter() - t0
        times.append(elapsed)
        vectors.append(vector)
        print(f"  [{i:02d}/{len(rows):02d}] {row['path'].name:<23} CLAP接口={elapsed*1000:.1f}ms", flush=True)
        del inputs, encoded
    print(f"CLAP 解码累计：{sum(decodes):.3f}s；接口平均：{np.mean(times)*1000:.1f}ms；中位：{np.median(times)*1000:.1f}ms")
    print(f"CLAP CUDA 分配峰值：{torch.cuda.max_memory_allocated(device)/2**20:.1f} MiB；保留峰值：{torch.cuda.max_memory_reserved(device)/2**20:.1f} MiB")
    return normalize_rows(np.stack(vectors))


def per_counter_elapsed(start):
    return perf_counter() - start


def validate_environment():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用；请使用已经验证过的项目 .venv")
    required = [clap.MODEL_DIR, panns.CHECKPOINT, panns.LABEL_CSV, beats.CHECKPOINT]
    required += [beats.ROOT_DIR / "codes" / f for f in ("BEATs.py", "backbone.py", "modules.py")]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"缺少本地模型或源码：{path}")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)


def collect():
    rows, missing = clap.collect_audio()
    if missing or len(rows) != 21:
        raise ValueError(f"需要原来的21条素材，缺失：{missing}；发现 {len(rows)} 条")
    for module in (panns, beats):
        other, missing = module.collect_audio()
        if missing or rows != other:
            raise ValueError("三个旧脚本的样本顺序、标签或来源组不一致")
    return rows


def extract_all(rows, clap_cpu=False):
    import torch
    features = {}
    extractors = (clap.extract_clap_features if clap_cpu else extract_clap_gpu,
                  panns.extract_panns_features, beats.extract_beats_features)
    for name, dim, extract in zip(MODELS, DIMS, extractors):
        print("\n" + "=" * 82)
        print(f"{name} 特征提取（模型顺序加载）", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        t0 = perf_counter()
        x = np.asarray(extract(rows), dtype=np.float64)
        if x.shape != (len(rows), dim) or not np.isfinite(x).all():
            raise ValueError(f"{name} 特征异常：{x.shape}")
        if not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-6):
            raise ValueError(f"{name} 未完成 L2 归一化")
        features[name] = x
        gc.collect()
        torch.cuda.empty_cache()
        print(f"{name}: {x.shape}，总耗时 {perf_counter()-t0:.3f}s", flush=True)
    return features


def vote(arrays, required):
    """只对同一条留组测试样本的预测投票；不读真实标签。"""
    if not arrays or not 1 <= required <= len(arrays):
        raise ValueError("投票参数异常")
    out = []
    for row in zip(*arrays):
        counts = Counter(v for v in row if v in EVENTS)
        if not counts:
            out.append(REJECT)
            continue
        label, n = counts.most_common(1)[0]
        tied = sum(v == n for v in counts.values()) > 1
        out.append(label if n >= required and not tied else REJECT)
    return np.asarray(out, dtype=object)


def evaluate(features, y_sound, y_event, groups):
    """复用旧版 SVM，所有预测均来自同一 LOGO 划分。"""
    results = {}
    for n in (1, 2, 3):
        for subset in itertools.combinations(MODELS, n):
            name = "+".join(subset)
            if n == 1:
                x = features[subset[0]]
            else:
                # 各模型块已独立归一化；拼接后再归一化，等权且保持总范数。
                x = normalize_rows(np.concatenate([features[m] for m in subset], axis=1))
            p3, _, p4, folds = clap.evaluate_svm(x, y_sound, y_event, groups)
            assert folds == len(set(groups))
            results[name + "/3类"] = p3
            results[name + "/4类映射"] = p4
    for suffix in ("/3类", "/4类映射"):
        preds = [results[m + suffix] for m in MODELS]
        results["三模型多数票" + suffix] = vote(preds, 2)
        results["三模型全票" + suffix] = vote(preds, 3)
    # 每个编码器内部先要求三类/四类映射一致，再给该编码器至多一票。
    # 不把同一特征编码器的两个 SVM 当成两个独立模型。
    internal = []
    for m in MODELS:
        p = vote([results[m + "/3类"], results[m + "/4类映射"]], 2)
        results[m + "/双策略一致"] = p
        internal.append(p)
    results["分层融合/至少两编码器一致"] = vote(internal, 2)
    results["分层融合/三个编码器一致"] = vote(internal, 3)
    full = "+".join(MODELS)
    results["三模型拼接/双策略一致"] = vote([results[full + "/3类"], results[full + "/4类映射"]], 2)
    return results


def metrics(y, p):
    accepted = p != REJECT
    correct = int((p == y).sum())
    wrong = int((accepted & (p != y)).sum())
    reject = int((~accepted).sum())
    return correct, wrong, reject


def report(rows, y, results):
    n = len(y)
    stats = {name: metrics(y, p) for name, p in results.items()}
    print("\n" + "=" * 82)
    print("所有方案汇总：先区分强制分类和允许拒绝的方案")
    print("覆盖率=接受数/总数；接受符合率=正确数/接受数；有效正确率=正确数/总数")
    for title, names in (("完整覆盖方案", [k for k,v in stats.items() if v[2]==0]),
                         ("存在拒绝的方案", [k for k,v in stats.items() if v[2]>0])):
        print("\n" + title + "（按有效正确率降序，同分优先少误判；非最终部署排名）")
        print(f"{'方案':<35} {'正确':>5} {'误判':>5} {'拒绝':>5} {'覆盖率':>10} {'接受符合率':>10} {'有效正确率':>10}")
        for name in sorted(names, key=lambda k: (-stats[k][0], stats[k][1], k)):
            c,w,r=stats[name]; a=c+w
            acc=f"{c/a:.1%}" if a else "N/A"
            print(f"{name:<35} {c:>5} {w:>5} {r:>5} {a/n:>10.1%} {acc:>10} {c/n:>10.1%}")
    print("\n逐条预测（正=正面，负=负面，中=中性，拒=不触发动作）")
    short={"positive":"正", "negative":"负", "neutral":"中", REJECT:"拒"}
    names = [m+"/3类" for m in MODELS] + ["三模型多数票/3类", "三模型全票/3类", "+".join(MODELS)+"/3类", "+".join(MODELS)+"/4类映射", "分层融合/至少两编码器一致", "分层融合/三个编码器一致"]
    print(f"{'文件':<23} 真实  CLAP PANNs BEATs 多数 全票 拼3 拼4 层2 层3")
    for i,row in enumerate(rows):
        print(f"{row['path'].name:<23}  {short[y[i]]}    " + "    ".join(short[results[k][i]] for k in names))
    print("\n各方案混淆矩阵：行=真实，列=正面/负面/中性/拒绝")
    for name,p in results.items():
        print(name)
        for label in EVENTS:
            mask=y==label
            counts=[int(((p==q)&mask).sum()) for q in (*EVENTS,REJECT)]
            print(f"  {CN[label]} ({int(mask.sum())}): {counts}")
    print("\n三模型直接三分类共同误判：")
    all_wrong = np.logical_and.reduce([results[m+"/3类"] != y for m in MODELS])
    for i in np.flatnonzero(all_wrong):
        print("  "+rows[i]['path'].name+" | 真实="+CN[y[i]]+" | "+" / ".join(m+"="+CN[results[m+"/3类"][i]] for m in MODELS))
    if not all_wrong.any():
        print("  无")
    print("\n注意：21条素材已用于多轮方案选择，不能据此宣称未知录音准确率。")
    print("拒绝不等于正确分类；中性是具体事件类别，拒绝是 no_action。")
    print("顺序提取特征的显存统计不是三个模型同时常驻的显存占用。")


def self_test():
    from pathlib import Path
    y_sound=np.array(["cheering"]*6+["applause"]*5+["booing"]*5+["crowd"]*5,dtype=object)
    y=np.array([clap.SOUND_TO_EVENT[s] for s in y_sound],dtype=object)
    groups=np.arange(21).astype(str).astype(object); groups[10]=groups[7]
    rng=np.random.default_rng(42)
    features={m:normalize_rows(rng.normal(size=(21,d))) for m,d in zip(MODELS,DIMS)}
    r=evaluate(features,y_sound,y,groups)
    assert len(r)==24, len(r)
    for pred in r.values():
        assert pred.shape==(21,)
        assert set(pred)<=set(EVENTS)|{REJECT}
        assert sum(metrics(y,pred))==21
    a=np.array(["positive","negative","neutral",REJECT],dtype=object)
    b=np.array(["positive","positive","neutral",REJECT],dtype=object)
    c=np.array(["negative","neutral","neutral","positive"],dtype=object)
    assert list(vote([a,b,c],2))==["positive",REJECT,"neutral",REJECT]
    assert list(vote([a,b,c],3))==[REJECT,REJECT,"neutral",REJECT]
    rows=[{"path":Path(f"sample{i}.wav")} for i in range(21)]
    report(rows,y,r)
    print("SELF-TEST OK: 24 strategies, 20 folds, voting and reporting.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clap-cpu",action="store_true",help="复用原 CLAP CPU 基线")
    parser.add_argument("--self-test",action="store_true",help="合成特征测试，不运行模型")
    args=parser.parse_args()
    if args.self_test:
        self_test(); return
    start=perf_counter()
    print("="*82)
    print("Ensemble V1 | CLAP + PANNs + BEATs | 决策级与特征级融合")
    print("21条音频 | 前8秒 | 相同20折留组验证 | 线性SVM C=1.0, balanced")
    print("CLAP设备："+("CPU（原版）" if args.clap_cpu else "CUDA"))
    validate_environment()
    rows=collect()
    y_sound=np.asarray([r['sound'] for r in rows],dtype=object)
    y=np.asarray([r['event'] for r in rows],dtype=object)
    groups=np.asarray([r['group'] for r in rows],dtype=object)
    if len(set(groups))!=20:
        raise ValueError("来源组数不是20，请检查素材")
    features=extract_all(rows,args.clap_cpu)
    print("\n开始统一留组 SVM 对照……",flush=True)
    t0=perf_counter(); results=evaluate(features,y_sound,y,groups)
    print(f"完成 {len(results)} 种策略，CPU 分类与融合耗时 {perf_counter()-t0:.3f}s")
    report(rows,y,results)
    print(f"总耗时：{perf_counter()-start:.3f}s")


if __name__=="__main__":
    main()
