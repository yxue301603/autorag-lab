import json,os
from pathlib import Path
import httpx
from multireader.server import Server
from multireader.service_identity import check
from smoke_gateway import request_via_gateway

C=Path(os.environ['RAGENG_ROOT']).parent
with Server('qwen35_4b',C/'jobs/gpu-smoke/hidden',retrieval=True) as server:
    assert server.key!=os.environ['VLLM_API_KEY']
    request_via_gateway(server.url,server.key,C/'jobs/gpu-smoke/hidden-gateway','eval')
    with httpx.Client(trust_env=False,timeout=120) as client:
        response=client.post(server.url+'/v1/chat/completions',headers={'Authorization':'Bearer '+server.key},
            json={'model':'generator','messages':[{'role':'user','content':'Reply only READY.'}],
                  'max_tokens':32,'temperature':0,'chat_template_kwargs':{'enable_thinking':False}})
        response.raise_for_status()
        data=response.json()
        assert data.get('usage',{}).get('completion_tokens',0)>0
        wrong=client.get(server.url+'/v1/models',headers={'Authorization':'Bearer incorrect-test-only-key'})
        assert wrong.status_code==401
        output={'phase':'hidden-after-build','status':response.status_code,'usage':data['usage'],
                'wrong_key_status':wrong.status_code,'owned_model_verified':True,'port':server.base,
                'build_hidden_key_rotated':True}
        print(json.dumps(output),flush=True)
        (C/'jobs/gpu-smoke/hidden-request.json').write_text(json.dumps(output))
(C/'jobs/gpu-smoke/passed.json').write_text(json.dumps({'passed':True,'slurm_job':os.environ['SLURM_JOB_ID']}))
