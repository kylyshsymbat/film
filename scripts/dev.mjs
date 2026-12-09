import {spawn} from 'node:child_process';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const production=process.argv.includes('--production');
const children=[];let stopping=false;
function stop(code=0){if(stopping)return;stopping=true;for(const child of children)child.kill();process.exitCode=code;}
for(const [exe,args] of [[process.env.PYTHON||'python',['-m','uvicorn','backend:app','--host','127.0.0.1','--port','8001']],[process.execPath,[path.join(root,'node_modules/next/dist/bin/next'),production?'start':'dev','-p','3000']]]){
 const child=spawn(exe,args,{cwd:exe===process.execPath?path.join(root,'web'):root,stdio:'inherit',windowsHide:true});children.push(child);
 child.on('error',error=>{console.error(error.message);stop(1)});child.on('exit',code=>{if(!stopping)stop(code||1)});
}
process.on('SIGINT',()=>stop());process.on('SIGTERM',()=>stop());
