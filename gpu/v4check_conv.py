# GLSL -> C++ (glm) for v4check.cpp: python3 v4check_conv.py OUT HEADER... ; only what shaders/v4_common.glsl, v4_solve.glsl and v4_fit.glsl use
import re,sys
t=''
for f in sys.argv[2:]:
    s=open(f).read()
    s=re.sub(r'layout\(set = 0, binding = 16[^\n]*\n','',s)
    s=re.sub(r'\b(?:inout|out|in) (float|int) (\w+)\[',r'\1 \2[',s)          # arrays: by reference already
    s=re.sub(r'\b(?:inout|out) (\w+) (\w+)',r'\1& \2',s)
    s=re.sub(r'(\d\.\d+(?:e-?\d+)?|\d+e-?\d+)(?![\w.])',r'\1f',s)             # float literals
    s=re.sub(r'\b(\w+(?:\.\w+)?)\.(xz|yz|xy|zw)\b',lambda m:'vec2(%s.%s,%s.%s)'%(m[1],m[2][0],m[1],m[2][1]),s)
    t+=s
open(sys.argv[1], 'w').write(t)
