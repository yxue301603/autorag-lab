import http.client
import json
from pathlib import Path
import ssl
C=Path(__file__).resolve().parent.parent
endpoint=json.loads((C/'provider/endpoint.json').read_text())
context=ssl.create_default_context(cafile=str(C/'provider/cert.pem'))
connection=http.client.HTTPSConnection(endpoint['host'],endpoint['port'],context=context,timeout=15)
token=(C/'provider/pubmedqa-build.token').read_text().strip()
connection.request('GET','/models',headers={'Authorization':'Bearer '+token})
response=connection.getresponse()
body=json.loads(response.read())
connection.close()
assert response.status==200
models=body.get('data',body.get('models',[]))
safe=[{key:row[key] for key in ('id','name','display_name','badge','badges','version','description','modelVersion') if key in row}
      for row in models if isinstance(row,dict) and 'deepseek' in str(row).lower()]
result={'http_status':response.status,'models':safe,'immutable_snapshot_verified':False,
        'evidence':'Provider advertised metadata; native runtime alias remains deepseek-flash'}
(C/'jobs/model-evidence.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
