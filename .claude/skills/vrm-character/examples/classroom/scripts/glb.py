import json,struct
def load(p):
    b=open(p,'rb').read(); assert b[:4]==b'glTF'
    n=struct.unpack('<I',b[12:16])[0]; j=json.loads(b[20:20+n]); o=20+n
    m=struct.unpack('<I',b[o:o+4])[0] if o<len(b) else 0
    return j,bytearray(b[o+8:o+8+m])
def save(p,j,bn):
    s=json.dumps(j,ensure_ascii=False,separators=(',',':')).encode(); s+=b' '*(-len(s)%4); bn=bytes(bn)+b'\0'*(-len(bn)%4)
    open(p,'wb').write(b'glTF'+struct.pack('<II',2,12+8+len(s)+8+len(bn))+struct.pack('<I',len(s))+b'JSON'+s+struct.pack('<I',len(bn))+b'BIN\0'+bn)
