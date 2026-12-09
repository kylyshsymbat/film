import {readFile} from 'node:fs/promises';
import path from 'node:path';
export const dynamic='force-dynamic';
export async function GET(){try{return new Response(await readFile(path.resolve(process.cwd(),'../model.html')),{headers:{'Content-Type':'text/html; charset=utf-8'}})}catch{return new Response('Not available',{status:404})}}
