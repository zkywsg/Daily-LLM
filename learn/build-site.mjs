// Publish only the standalone site. The archived course build stays out of Pages.
import {build} from 'esbuild'
import {mkdirSync,rmSync,writeFileSync,readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import {createHash} from 'node:crypto'
const here=fileURLToPath(new URL('.',import.meta.url))
const out=join(here,'_site')
rmSync(out,{recursive:true,force:true})
mkdirSync(out,{recursive:true})
const bundle=await build({
 absWorkingDir:here,entryPoints:['site/main.tsx'],outdir:out,entryNames:'daily-[hash]',
 assetNames:'media/[name]-[hash]',publicPath:'./',
 loader:{'.jpg':'file','.jpeg':'file','.png':'file','.webp':'file'},
 jsx:'automatic',bundle:true,minify:true,target:'es2020',metafile:true,legalComments:'external'
})
const asset=ext=>Object.keys(bundle.metafile.outputs).find(f=>/(?:^|\/)daily-[^/]+$/.test(f)&&f.endsWith(ext)).split('/').pop()
const engine=['3-llm/tf-04-mini-gpt/demo/model.js','3-llm/_shared/minigpt.js']
 .map(f=>readFileSync(join(here,f),'utf8')).join('\n;\n')
const model='model-'+createHash('sha256').update(engine).digest('hex').slice(0,12)+'.js'
writeFileSync(join(out,model),engine)
writeFileSync(join(out,'.nojekyll'),'')
writeFileSync(join(out,'index.html'),`<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='6' fill='%23faf8ef'/%3E%3Cpath fill='%2328322f' d='M4 4h8v6H4zM20 4h8v6h-8zM6 14h7v6H6zM19 14h7v6h-7zM13 22h6v4h-6z'/%3E%3C/svg%3E">
<title>Daily LLM · 人工智能演进图鉴</title>
<meta name="description" content="1943–2027 人工智能三线演进图鉴：436 条中英双语动态、108 节点交互演进地图、30 个精选 AI 开源项目、浏览器本地迷你 GPT 实验与公众号/X 图卡及配图生成。">
<link rel="stylesheet" href="./${asset('.css')}">
<script defer src="./${model}"></script>
<script defer src="./${asset('.js')}"></script>
</head><body><div id="root"></div><noscript>请开启 JavaScript 查看技术图鉴。</noscript></body></html>`)
console.log('site ->',out)
