import json,os
from pathlib import Path
import httpx
from smoke_gateway import request_via_gateway
port=os.environ['VLLM_PORT']
with httpx.Client(trust_env=False,timeout=120) as client:
    response=client.post('http://127.0.0.1:'+port+'/v1/chat/completions',
        headers={'Authorization':'Bearer '+os.environ['VLLM_API_KEY']},
        json={'model':'generator','messages':[{'role':'user','content':'Reply only READY.'}],
              'max_tokens':32,'temperature':0,'chat_template_kwargs':{'enable_thinking':False}})
    response.raise_for_status()
    data=response.json()
    assert data.get('usage',{}).get('completion_tokens',0)>0
    output={'phase':os.environ.get('SMOKE_PHASE'),'status':response.status_code,'usage':data['usage']}
    print(json.dumps(output),flush=True)
    Path(os.environ['RAGENG_ROOT']).parent.joinpath('jobs/gpu-smoke/build-request.json').write_text(json.dumps(output))
request_via_gateway('http://127.0.0.1:'+port,os.environ['VLLM_API_KEY'],Path(os.environ['RAGENG_ROOT']).parent/'jobs/gpu-smoke/build-gateway','build')
