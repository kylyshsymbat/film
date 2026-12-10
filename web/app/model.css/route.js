import {readFile} from 'node:fs/promises';
import path from 'node:path';
export async function GET(){return new Response(await readFile(path.resolve(process.cwd(),'../model.css')),{headers:{'Content-Type':'text/css; charset=utf-8','Cache-Control':'no-store'}})}
