"""FastAPI transport; existing domain handlers retain account and database behavior."""
import io
from contextlib import asynccontextmanager
from email.message import Message
from fastapi import FastAPI, Request
from fastapi.responses import Response, JSONResponse
from starlette.concurrency import run_in_threadpool
import server

class ApiHandler(server.Handler):
    def __init__(self, path, headers, body):
        self.path=path
        self.headers=Message()
        for key,value in headers.items(): self.headers[key]=value
        self.headers.replace_header('Content-Length',str(len(body))) if 'Content-Length' in self.headers else self.headers.__setitem__('Content-Length',str(len(body)))
        self.rfile=io.BytesIO(body)
        self.result=None
    def send_json(self,status,body,cookie=None):
        self.result=JSONResponse(body,status_code=status,headers={'Set-Cookie':cookie} if cookie else {})

@asynccontextmanager
async def lifespan(app):
    server.init_db()
    yield
app=FastAPI(title='Filmora ML API',lifespan=lifespan)
GET_PATHS={'me','health','catalog'}
POST_PATHS={'register','login','logout','profile','catalog','feedback','recommendations'}
@app.api_route('/api/{endpoint}',methods=['GET','POST'])
async def api(endpoint:str,request:Request):
    allowed=GET_PATHS if request.method=='GET' else POST_PATHS
    if endpoint not in allowed: return JSONResponse({'ok':False,'error':'Unknown endpoint'},status_code=404)
    body=await request.body()
    if len(body)>4_000_000:return Response(status_code=413)
    handler=ApiHandler('/api/'+endpoint,request.headers,body)
    try:
        await run_in_threadpool(handler.do_GET if request.method=='GET' else handler.do_POST)
        return handler.result
    except Exception:
        return JSONResponse({'ok':False,'error':'Database unavailable. Check server configuration.'},status_code=503)
