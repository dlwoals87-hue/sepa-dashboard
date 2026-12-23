import re,base64,gzip,json
s=''.join(l.split('[B64] ')[1].strip() for l in open('/home/user/w/v2.log') if '[B64] ' in l and 'print' not in l)
json.dump(json.loads(gzip.decompress(base64.b64decode(s))),open('/home/user/w/v2.json','w'))
