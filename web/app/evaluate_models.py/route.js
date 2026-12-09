import {readFile} from 'node:fs/promises';
import path from 'node:path';
export const dynamic='force-dynamic';
export async function GET(){try{return new Response(await readFile(path.resolve(process.cwd(),'../evaluate_models.py')),{headers:{'Content-Type':'text/plain; charset=utf-8'}})}catch{return new Response('Not available',{status:404})}}
