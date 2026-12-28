"""glb / vrm の読み書き。numpy だけで動く。"""
import json, struct
import numpy as np

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def load(path):
    """(json, bytearray) を返す"""
    b = open(path, 'rb').read()
    if b[:4] != b'glTF':
        raise SystemExit(f'{path} は glb / vrm ではありません')
    n = struct.unpack('<I', b[12:16])[0]
    j = json.loads(b[20:20 + n])
    o = 20 + n
    m = struct.unpack('<I', b[o:o + 4])[0] if o < len(b) else 0
    return j, bytearray(b[o + 8:o + 8 + m])


def save(path, j, bn):
    s = json.dumps(j, ensure_ascii=False, separators=(',', ':')).encode()
    s += b' ' * (-len(s) % 4)
    bn = bytes(bn) + b'\0' * (-len(bn) % 4)
    with open(path, 'wb') as f:
        f.write(b'glTF' + struct.pack('<II', 2, 12 + 8 + len(s) + 8 + len(bn)) + struct.pack('<I', len(s)) + b'JSON' + s
                + struct.pack('<I', len(bn)) + b'BIN\0' + bn)


def accessor(j, b, i):
    """アクセサを (個数, 成分) の配列で返す。sparse と byteStride と normalized に対応"""
    a = j['accessors'][i]
    c, dt, n = NC[a['type']], CT[a['componentType']], a['count']
    sz = np.dtype(dt).itemsize
    r = np.zeros((n, c), dt)
    if 'bufferView' in a:
        v = j['bufferViews'][a['bufferView']]
        o = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        st = v.get('byteStride', 0) or c * sz
        r = np.ndarray((n, c), dt, bytes(b[o:o + st * (n - 1) + c * sz]), 0, (st, sz)).copy()
    if 'sparse' in a:
        s = a['sparse']
        vi, vv = (j['bufferViews'][s[k]['bufferView']] for k in ('indices', 'values'))
        o = vi.get('byteOffset', 0) + s['indices'].get('byteOffset', 0)
        it = CT[s['indices']['componentType']]
        ix = np.frombuffer(bytes(b[o:o + s['count'] * np.dtype(it).itemsize]), it)
        o = vv.get('byteOffset', 0) + s['values'].get('byteOffset', 0)
        r[ix] = np.frombuffer(bytes(b[o:o + s['count'] * c * sz]), dt).reshape(-1, c)
    if a.get('normalized') and dt is not np.float32:
        r = r.astype(np.float32) / np.iinfo(dt).max
    return r


def image_bytes(j, b, tex):
    """テクスチャ番号から画像のバイト列"""
    v = j['bufferViews'][j['images'][j['textures'][tex]['source']]['bufferView']]
    o = v.get('byteOffset', 0)
    return bytes(b[o:o + v['byteLength']])
