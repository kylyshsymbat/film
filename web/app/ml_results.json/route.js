import {readFile} from 'node:fs/promises';
import path from 'node:path';
export const dynamic='force-dynamic';
export async function GET(){try{return new Response(await readFile(path.resolve(process.cwd(),'../ml_results.json')),{headers:{'Content-Type':'application/json'}})}catch{return new Response('Not available',{status:404})}}
