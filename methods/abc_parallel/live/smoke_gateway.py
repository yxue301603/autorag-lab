import asyncio
import json
from pathlib import Path
import httpx
from gateway.gateway import build_app


def request_via_gateway(url,key,directory,mode):
    source=Path(__file__).resolve().parent.parent/'bench/data/formal-v2/pubmedqa/public/train.jsonl'
    record=json.loads(source.open().readline())
    public_question=record.get('question',record.get('query','Reply READY'))
    assert isinstance(public_question,str)
    async def exercise():
        path=Path(directory);path.mkdir(parents=True,exist_ok=True)
        app=build_app(mode,url,key,'test-only-admin',str(path/'gateway_eval.jsonl'),
                      {'calls':4,'tokens':32000,'seconds':60})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://gateway',timeout=120) as client:
            if mode=='eval':
                opened=await client.post('/admin/open',headers={'X-Admin-Token':'test-only-admin'},json={'qid':'smoke-1'})
                opened.raise_for_status()
            response=await client.post('/v1/chat/completions',json={'model':'generator',
                'messages':[{'role':'user','content':public_question}], 'max_tokens':32,
                'temperature':0,'chat_template_kwargs':{'enable_thinking':False}})
            response.raise_for_status()
            data=response.json()
            assert data.get('usage',{}).get('completion_tokens',0)>0
            if mode=='eval':
                closed=await client.post('/admin/close',headers={'X-Admin-Token':'test-only-admin'},json={'qid':'smoke-1'})
                closed.raise_for_status()
                assert closed.json()['calls']==1 and closed.json()['completion_tokens']>0
            receipt={'mode':mode,'status':response.status_code,'usage':data['usage'],'candidate_authorization_header':False}
            (path/'gateway-receipt.json').write_text(json.dumps(receipt))
            print(json.dumps(receipt),flush=True)
        for callback in app.router.on_shutdown:
            await callback()
    asyncio.run(exercise())
