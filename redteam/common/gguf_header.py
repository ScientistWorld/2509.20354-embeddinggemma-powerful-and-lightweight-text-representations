import struct, sys
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def rd(f, fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
def rstr(f): n = rd(f,'Q'); return f.read(n).decode('utf-8','replace')
def rval(f, t):
    if t == 8: return rstr(f)
    if t == 9:
        at = rd(f,'I'); n = rd(f,'Q')
        vals = [rval(f, at) for _ in range(n)]
        return f"<array len={n}>"
    return rd(f, T[t])
for p in sys.argv[1:]:
    with open(p,'rb') as f:
        assert f.read(4) == b'GGUF'; ver = rd(f,'I'); nt = rd(f,'Q'); nkv = rd(f,'Q')
        kv = {}
        for _ in range(nkv):
            k = rstr(f); t = rd(f,'I'); kv[k] = rval(f,t)
        names = []
        for _ in range(nt):
            n = rstr(f); nd = rd(f,'I'); dims=[rd(f,'Q') for _ in range(nd)]; tt = rd(f,'I'); off = rd(f,'Q'); names.append((n,dims,tt))
    print('==', p.split('/')[-1], 'tensors', nt)
    for k, v in kv.items():
        if 'token' in k and 'add' not in k and 'model' not in k and 'pre' not in k: continue
        print('  ', k, '=', v)
    print('   non-block tensors:', [(n,d) for n,d,t in names if not n.startswith('blk.')])
