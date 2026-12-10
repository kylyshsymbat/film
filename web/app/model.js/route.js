import {readFile} from 'node:fs/promises';
import path from 'node:path';
export async function GET(){return new Response(await readFile(path.resolve(process.cwd(),'../model.js')),{headers:{'Content-Type':'application/javascript; charset=utf-8','Cache-Control':'no-store'}})}
