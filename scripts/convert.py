#!/usr/bin/env python3
"""Range les modèles d'image de Fijery (fond, objets) dans un seul GGUF : poids en F16, graphe et réglages en métadonnées.
Besoin : onnx, onnxruntime, numpy, tflite, et pour --ref pillow et ai-edge-litert (scripts/convert.sh les installe). Les fichiers sont lus comme des données.
  convert.py <dossier des sources> <sortie.gguf> [--ref dossier photo]   --ref : ce que rendent ONNX Runtime et LiteRT sur cette photo, pour l'essai"""
import collections, json, os, struct, sys, zipfile
import numpy as np, onnx, onnxruntime as ort, tflite
from onnx import numpy_helper as nh
from PIL import Image

# nom : (fichier, tâche, côté, moyenne, écart, licence, source, ce qui sort). Entrée = (pixel 0..255 - moyenne) / écart, RVB.
M255 = lambda m: [x * 255 for x in m]
MODELES = {
    "u2netp": ("u2netp.onnx", "fond", 320, M255([.485, .456, .406]), M255([.229, .224, .225]), "Apache-2.0", "xuebinqin/U-2-Net", "etale"),
    "modnet": ("modnet.onnx", "portrait", 512, [127.5] * 3, [127.5] * 3, "Apache-2.0", "ZHKKKe/MODNet", "alpha"),
    "sinet": ("sinet/sinet.onnx", "apercu", 256, [0.] * 3, [255.] * 3, "MIT", "qualcomm/SINet", "deux"),
    "efficientdet": ("efficientdet_lite0.tflite", "objets", 320, [127.] * 3, [128.] * 3, "Apache-2.0", "google/mediapipe", "boites"),
}

PLEINS = {"u2netp"}   # en F32 : son masque bouge de 0,02 en F16, pour 2,3 Mo gagnés
PETIT = int(os.environ.get("PETIT", 10000))   # et les petites couches de tous : elles pèsent peu et portent les bords


class Graphe:
    """Suite d'opérations sur des tableaux C×H×L ; une image à la fois."""
    def __init__(self): self.ops, self.poids, self.forme, self.vus = [], {}, {}, {}
    def pose(self, a):   # des poids partagés entre étages ne sont écrits qu'une fois
        a = np.ascontiguousarray(a, np.float32); n = self.vus.setdefault((a.shape, a.tobytes()), f"p{len(self.poids)}"); self.poids[n] = a; return n
    def op(self, nom, entrees, sortie, forme, **r):
        self.ops.append(dict(o=nom, e=entrees, s=sortie, **r)); self.forme[sortie] = [int(x) for x in forme]


def chw(s):
    s = list(s); s = s[1:] if len(s) in (2, 4) and s[0] == 1 else s
    return [s[0], 1, 1] if len(s) == 1 else s


def onnx_graphe(chemin, cote, sortie=None):
    """Formes figées, constantes calculées et normalisations fondues par ONNX Runtime ; puis traduction, opération par opération."""
    m = onnx.load(chemin)
    if sortie is None: sortie = m.graph.output[0].name
    del m.graph.output[:]; m.graph.output.append(onnx.helper.make_tensor_value_info(sortie, 1, None))
    e = m.graph.input[0].name
    for d, v in zip(m.graph.input[0].type.tensor_type.shape.dim, (1, 3, cote, cote)): d.ClearField("dim_param"); d.dim_value = v
    tmp = f"{chemin}.{os.getpid()}.onnx"; o = ort.SessionOptions(); o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    o.optimized_model_filepath = tmp; o.log_severity_level = 3; ort.InferenceSession(m.SerializeToString(), o, providers=["CPUExecutionProvider"])
    m = onnx.load(tmp); g = m.graph; os.remove(tmp)
    # toutes les valeurs intermédiaires, pour leurs formes
    tout = onnx.ModelProto(); tout.CopyFrom(m); noms = [s for n in g.node for s in n.output if s]
    del tout.graph.output[:]; tout.graph.output.extend(onnx.ValueInfoProto(name=s) for s in noms)
    o = ort.SessionOptions(); o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL; o.log_severity_level = 3
    v = ort.InferenceSession(tout.SerializeToString(), o, providers=["CPUExecutionProvider"]).run(None, {e: np.random.default_rng(0).random((1, 3, cote, cote), np.float32)})
    forme = {n: list(x.shape) for n, x in zip(noms, v)}; forme[e] = [1, 3, cote, cote]
    K = {i.name: nh.to_array(i) for i in g.initializer}
    G = Graphe(); G.forme["x"] = [3, cote, cote]; A = {e: "x"}  # nom ONNX -> le nôtre
    mele = {}  # sorties de Reshape à 5 dimensions, en attendant la fin d'un mélange de canaux
    def nom(n): return A[n]
    for i, n in enumerate(g.node):
        r = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}; t = n.op_type; s = n.output[0]; x = n.input; f = forme[s]
        def fais(o, ent, **k): A[s] = f"v{i}"; G.op(o, ent, A[s], chw(f), **k)
        if t == "Identity" or t == "Cast": A[s] = nom(x[0])
        elif t == "Conv":
            w = K[x[1]]; b = K[x[2]] if len(x) > 2 and x[2] else np.zeros(w.shape[0]); assert r.get("auto_pad", b"NOTSET") == b"NOTSET"
            p, gr = r.get("pads", [0] * 4), r.get("group", 1); q = forme[x[0]][1]
            if gr not in (1, q):   # quelques groupes : autant de convolutions, puis recollées
                assert not any(p) and list(w.shape[2:]) == [1, 1]; bouts = []; ci, co = q // gr, f[1] // gr
                for j in range(gr):
                    a, z = f"v{i}c{j}", f"v{i}g{j}"; G.op("coupe", [nom(x[0])], a, [ci] + f[2:], d=j * ci); bouts.append(z)
                    G.op("conv", [a], z, [co] + f[2:], w=G.pose(w[j * co:(j + 1) * co]), b=G.pose(b[j * co:(j + 1) * co]), g=1, k=[1, 1], pas=1, d=1, p=[0] * 4)
                fais("colle", bouts); continue
            fais("conv", [nom(x[0])], w=G.pose(w), b=G.pose(b), g=r.get("group", 1), k=list(w.shape[2:]), pas=r.get("strides", [1, 1])[0], d=r.get("dilations", [1, 1])[0], p=p)
        elif t in ("Gemm", "MatMul") and x[1] in K:   # sur un vecteur : une convolution 1×1
            w = K[x[1]]; w = w if r.get("transB") else w.T; b = K[x[2]].reshape(-1) if len(x) > 2 else np.zeros(w.shape[0])
            fais("conv", [nom(x[0])], w=G.pose(w[..., None, None]), b=G.pose(b), g=1, k=[1, 1], pas=1, d=1, p=[0] * 4)
        elif t == "Relu": fais("borne", [nom(x[0])], a=0., z=None)
        elif t == "Clip": fais("borne", [nom(x[0])], a=float(K[x[1]]), z=float(K[x[2]]))
        elif t == "PRelu": fais("prelu", [nom(x[0])], w=G.pose(np.broadcast_to(K[x[1]].reshape(-1), (f[1],))))
        elif t == "Sigmoid": fais("sigmoide", [nom(x[0])])
        elif t == "Softmax": assert r.get("axis", -1) in (1, -3); fais("softmax", [nom(x[0])])
        elif t == "BatchNormalization":
            c, b, mu, var = (K[q] for q in x[1:5]); k = c / np.sqrt(var + r.get("epsilon", 1e-5)); fais("echelle", [nom(x[0])], w=G.pose(k), b=G.pose(b - mu * k))
        elif t == "InstanceNormalization": fais("instance", [nom(x[0])], w=G.pose(K[x[1]]), b=G.pose(K[x[2]]), eps=r.get("epsilon", 1e-5))
        elif t in ("Add", "Mul", "Sub", "Div"):
            k = [q for q in x if q in K]
            if not k: fais({"Add": "plus", "Mul": "fois", "Sub": "moins", "Div": "div"}[t], [nom(q) for q in x])
            else:   # une constante, par canal : une échelle
                autre = nom(x[1] if x[0] in K else x[0]); c = G.forme[autre][0]; q = K[k[0]].astype(np.float32); assert q.size in (1, c), (t, q.shape); q = np.broadcast_to(q.reshape(-1), (c,)); un, z = np.ones(c), np.zeros(c);
                assert not (t == "Div" and x[0] in K)
                a, b = (un, q) if t == "Add" else (q, z) if t == "Mul" else (1 / q, z) if t == "Div" else (-un, q) if x[0] in K else (un, -q)
                fais("echelle", [autre], w=G.pose(a), b=G.pose(b))
        elif t in ("MaxPool", "AveragePool"): assert not any(r.get("pads", [0])); fais("max" if t == "MaxPool" else "moy", [nom(x[0])], k=r["kernel_shape"][0], pas=r["strides"][0])
        elif t in ("GlobalAveragePool",) or (t == "ReduceMean" and np.prod(f) == forme[x[0]][1]): fais("moyenne", [nom(x[0])])
        elif t == "ReduceMax": A[s] = f"v{i}"; G.op("maxcanal", [nom(x[0])], A[s], [1] + forme[x[0]][2:])
        elif t == "Resize":
            c = r.get("coordinate_transformation_mode", b"half_pixel").decode(); assert r["mode"] == b"linear" and c in ("pytorch_half_pixel", "half_pixel", "align_corners"), (c, r["mode"])
            fais("taille", [nom(x[0])], mode="coins" if c == "align_corners" else "centres")
        elif t == "Concat": assert r["axis"] in (1, -3); fais("colle", [nom(q) for q in x])
        elif t in ("Slice", "Split"):
            if t == "Split":
                d = 0
                for j, q in enumerate(n.output): c = forme[q][1]; A[q] = f"v{i}_{j}"; G.op("coupe", [nom(x[0])], A[q], chw(forme[q]), d=d); d += c
            else:
                deb, axe = K[x[1]].reshape(-1), K[x[3]].reshape(-1); assert list(axe) == [1] and (len(x) < 5 or K[x[4]].reshape(-1)[0] == 1); d = int(deb[0]); fais("coupe", [nom(x[0])], d=d if d >= 0 else d + forme[x[0]][1])
        elif t in ("Reshape", "Transpose", "Unsqueeze", "Squeeze", "Expand", "Flatten", "GatherND"):
            a = forme[x[0]]
            if t == "Reshape" and len(f) == 5: mele[s] = (nom(x[0]), f, None)
            elif t == "Transpose" and x[0] in mele: assert list(r["perm"]) == [0, 2, 1, 3, 4]; mele[s] = mele[x[0]]
            elif t == "Reshape" and x[0] in mele: src, ff, _ = mele[x[0]]; fais("melange", [src], g=ff[1])
            elif t in ("Reshape", "Unsqueeze", "Squeeze", "Flatten") and np.prod(a) == np.prod(f): A[s] = nom(x[0]); assert chw(f) == G.forme[A[s]] or np.prod(f) == max(f) or f[-2:] == a[-2:], (n.name, a, f)
            elif t == "GatherND" and a[1] == 1 and list(K[x[1]].shape) == [a[0], 1]:   # canaux permutés (RVB → BVR) : une convolution 1×1
                w = np.eye(a[0])[K[x[1]].reshape(-1)]; A[s] = f"v{i}"; G.op("conv", [nom(x[0])], A[s], G.forme[nom(x[0])], w=G.pose(w[..., None, None]), b=G.pose(np.zeros(a[0])), g=1, k=[1, 1], pas=1, d=1, p=[0] * 4)
            elif t == "Expand": A[s] = nom(x[0])   # la diffusion se fait dans fois
            else: raise SystemExit(f"{chemin} : {t} {a} -> {f} {r}")
        else: raise SystemExit(f"{chemin} : opération inconnue {t}")
    return G, [A[sortie]], lambda im: [ort.InferenceSession(chemin, providers=["CPUExecutionProvider"]).run([sortie], {e: im[None]})[0][0]]


def tflite_graphe(chemin, cote):
    """EfficientDet-Lite0 : s'arrête aux dix convolutions finales (5 étages × classes, boîtes) ; le tri des boîtes est dans le moteur."""
    brut = open(chemin, "rb").read(); m = tflite.Model.GetRootAsModel(brut, 0); g = m.Subgraphs(0)
    B = {v: k for k, v in vars(tflite.BuiltinOperator).items() if isinstance(v, int)}; G = Graphe(); G.forme["x"] = [3, cote, cote]; A = {int(g.Inputs(0)): "x"}
    def T(i): t = g.Tensors(i); return t, [int(q) for q in t.ShapeAsNumpy()]
    def K(i): t, s = T(i); d = m.Buffers(t.Buffer()).DataAsNumpy(); assert t.Type() == 0; return np.frombuffer(d.tobytes(), np.float32).reshape(s)
    def opt(o, C): c = C(); q = o.BuiltinOptions(); c.Init(q.Bytes, q.Pos); return c
    def borde(n, k, p, same, d=1):
        if not same: return 0, 0
        s = -(-n // p); t = max(0, (s - 1) * p + (k - 1) * d + 1 - n); return t // 2, t - t // 2
    ACT = {0: None, 1: [0., None], 3: [0., 6.]}; finales = {}
    for i in range(g.OperatorsLength()):
        o = g.Operators(i); c = m.OperatorCodes(o.OpcodeIndex()); t = B[max(c.BuiltinCode(), c.DeprecatedBuiltinCode())]; E = [int(q) for q in o.InputsAsNumpy()]; S = int(o.Outputs(0)); _, f = T(S); s = f"v{i}"
        if t in ("RESHAPE", "CONCATENATION", "LOGISTIC"):
            if t == "RESHAPE": finales[E[0]] = f[2]
            continue
        _, fe = T(E[0]); A[S] = s; forme = [f[3], f[1], f[2]]; act = None
        if t in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            q = opt(o, tflite.Conv2DOptions if t == "CONV_2D" else tflite.DepthwiseConv2DOptions); w = K(E[1]); b = K(E[2]); same = q.Padding() == 0; assert q.DilationHFactor() == 1 and q.StrideH() == q.StrideW()
            w = w.transpose(0, 3, 1, 2) if t == "CONV_2D" else w.transpose(3, 0, 1, 2); (h0, h1), (l0, l1) = borde(fe[1], w.shape[2], q.StrideH(), same), borde(fe[2], w.shape[3], q.StrideW(), same); act = ACT[q.FusedActivationFunction()]
            G.op("conv", [A[E[0]]], s, forme, w=G.pose(w), b=G.pose(b), g=1 if t == "CONV_2D" else w.shape[0], k=list(w.shape[2:]), pas=q.StrideH(), d=1, p=[h0, l0, h1, l1])
        elif t == "ADD": q = opt(o, tflite.AddOptions); act = ACT[q.FusedActivationFunction()]; G.op("plus", [A[e] for e in E], s, forme)
        elif t == "MAX_POOL_2D": q = opt(o, tflite.Pool2DOptions); p = borde(fe[1], q.FilterHeight(), q.StrideH(), q.Padding() == 0); G.op("max", [A[E[0]]], s, forme, k=q.FilterHeight(), pas=q.StrideH(), avant=p[0])
        elif t == "RESIZE_NEAREST_NEIGHBOR": q = opt(o, tflite.ResizeNearestNeighborOptions); assert not q.AlignCorners(); G.op("taille", [A[E[0]]], s, forme, mode="proche_c" if q.HalfPixelCenters() else "proche")
        else: raise SystemExit(f"{chemin} : opération inconnue {t}")
        if act: G.op("borne", [s], s + "a", forme, a=act[0], z=act[1]); A[S] = s + "a"
    et = sorted(finales, key=lambda q: (finales[q] == 4, -T(q)[1][1])); assert len(et) == 10
    def ref(im):
        from ai_edge_litert.interpreter import Interpreter
        q = Interpreter(chemin); q.allocate_tensors(); q.set_tensor(q.get_input_details()[0]["index"], im.transpose(1, 2, 0)[None]); q.invoke(); return [q.get_tensor(d["index"])[0] for d in sorted(q.get_output_details(), key=lambda d: d["shape"][2] == 4)]
    return G, [A[q] for q in et], ref


def allege(G, sorties):
    """Bornes fondues dans la convolution d'avant ; ops inutiles retirées."""
    usage = collections.Counter(e for o in G.ops for e in o["e"]); usage.update(sorties); fait = {o["s"]: o for o in G.ops}; ren, ops = {}, []
    for o in G.ops:
        o["e"] = [ren.get(e, e) for e in o["e"]]; a = fait.get(o["e"][0])
        if o["o"] == "borne" and a and a["o"] in ("conv", "echelle", "plus") and usage[a["s"]] == 1 and "a" not in a: a["a"], a["z"] = o["a"], o["z"]; ren[o["s"]] = a["s"]; fait[o["s"]] = a; continue
        ops.append(o)
    sorties = [ren.get(s, s) for s in sorties]; utile, garde = set(sorties), []
    for o in reversed(ops):
        if o["s"] in utile: garde.append(o); utile.update(o["e"])
    G.ops = garde[::-1]; w = {o[k] for o in G.ops for k in ("w", "b") if k in o}; G.poids = {k: v for k, v in G.poids.items() if k in w}
    return sorties


def ecris(chemin, meta, tenseurs):
    """GGUF v3 : https://github.com/ggml-org/ggml/blob/master/docs/gguf.md"""
    def ch(s): s = s.encode(); return struct.pack("<Q", len(s)) + s
    def val(v):
        if isinstance(v, str): return 8, ch(v)
        if isinstance(v, bool): return 7, struct.pack("<?", v)
        if isinstance(v, int): return 4, struct.pack("<I", v)
        if isinstance(v, float): return 6, struct.pack("<f", v)
        t = val(v[0])[0]; return 9, struct.pack("<IQ", t, len(v)) + b"".join(val(x)[1] for x in v)
    o = [b"GGUF", struct.pack("<IQQ", 3, len(tenseurs), len(meta))]
    for k, v in meta: t, d = val(v); o += [ch(k), struct.pack("<I", t), d]
    pos, corps = 0, []
    for n, a, f16 in tenseurs:
        d = a.astype("<f2" if f16 else "<f4").tobytes(); o += [ch(n), struct.pack("<I", a.ndim), struct.pack(f"<{a.ndim}Q", *a.shape[::-1]), struct.pack("<IQ", 1 if f16 else 0, pos)]
        d += bytes(-len(d) % 32); corps.append(d); pos += len(d)
    t = b"".join(o)
    with open(chemin + ".part", "wb") as f: f.write(t + bytes(-len(t) % 32)); f.writelines(corps)
    os.replace(chemin + ".part", chemin)


def main():
    src, sortie = sys.argv[1:3]; ref, photo = sys.argv[4:6] if len(sys.argv) > 5 else (None, None)
    etiq = zipfile.ZipFile(f"{src}/efficientdet_lite0.tflite"); noms = etiq.read(etiq.namelist()[0]).decode().split("\n"); noms = [x.strip() for x in noms][:90]
    meta = [("general.architecture", "fijery"), ("general.name", "Fijery"), ("general.file_type", 1), ("general.alignment", 32), ("fijery.version", 1), ("fijery.modeles", list(MODELES))]; tens = []
    for m, (fich, tache, cote, moy, ec, lic, ou, fin) in MODELES.items():
        ch = f"{src}/{fich}"; G, S, fref = (tflite_graphe if fich.endswith("tflite") else onnx_graphe)(ch, cote); S = allege(G, S)
        meta += [(f"fijery.{m}.{k}", v) for k, v in dict(tache=tache, cote=cote, moyenne=[float(x) for x in moy], ecart=[float(x) for x in ec], licence=lic, source=ou, fin=fin,
                 graphe=json.dumps(dict(ops=[dict(o, f=G.forme[o["s"]]) for o in G.ops], sorties=S), separators=(",", ":"))).items()]
        if fin == "boites": meta.append((f"fijery.{m}.noms", noms))
        for n, a in G.poids.items():   # F16, chaque sortie ramenée à 1 au plus : des canaux entiers valent 1e-6, que le F16 effacerait
            if a.ndim != 4 or m in PLEINS or a.size <= PETIT: tens.append((f"{m}.{n}", a, False)); continue
            e = np.abs(a).max((1, 2, 3)); e[e == 0] = 1; tens += [(f"{m}.{n}", a / e[:, None, None, None], True), (f"{m}.{n}.e", e, False)]
        print(f"{m:13} {len(G.ops):4} opérations {collections.Counter(o['o'] for o in G.ops).most_common()}  {sum(a.size for a in G.poids.values()) / 1e6:.2f} M")
        if ref:
            os.makedirs(ref, exist_ok=True); im = np.asarray(Image.open(photo).convert("RGB").resize((cote, cote)), np.float32).transpose(2, 0, 1)
            im = np.ascontiguousarray((im - np.float32(moy)[:, None, None]) / np.float32(ec)[:, None, None])
            im.tofile(f"{ref}/{m}.entree"); np.concatenate([x.reshape(-1) for x in fref(im)]).astype(np.float32).tofile(f"{ref}/{m}.sortie")
    ecris(sortie, meta, tens); print(f"{sortie} : {os.path.getsize(sortie) / 1e6:.1f} Mo, {len(tens)} tenseurs")


if __name__ == "__main__": main()
