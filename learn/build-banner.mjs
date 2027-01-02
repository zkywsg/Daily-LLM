// Render the repository banner with Node. No fonts or browser required.
import {writeFileSync} from 'node:fs'
const ink='#223e40', cream='#fffdf1', mint='#8ed9bf', peach='#ff9f70', sun='#ffda65'
const parts=[]
function r(x,y,w,h,c=ink){
 parts.push(`<path fill="${c}" d="M${x} ${y}h${w}v${h}H${x}Z"/>`)
}
const letters={
 D:'11110 11001 11001 11001 11001 11001 11110',
 A:'01110 11001 11001 11111 11001 11001 11001',
 I:'1111 0110 0110 0110 0110 0110 1111',
 L:'11000 11000 11000 11000 11000 11000 11111',
 Y:'11001 11001 11001 01110 00100 00100 00100',
 M:'1100011 1110111 1111111 1101011 1100011 1100011 1100011'
}
function stamp(x,y,s,rows,palette){
 rows.forEach((line,j)=>[...line].forEach((c,i)=>{if(palette[c])r(x+i*s,y+j*s,s,s,palette[c])}))
}
r(0,0,480,108,'#e6f5f1')
for(let k=0;k<25;k++){
 const w=Math.round(Math.sqrt(156-(k-12)**2))
 r(402-w,14+k,w*2,1,sun)
}
for(const [x,y] of [[7,22],[74,9],[351,21],[433,12]]){
 r(x,y+6,31,3,cream);r(x+6,y+3,19,3,cream);r(x+10,y,9,3,cream)
}
for(let x=0;x<480;x+=3){
 const hill=(p,h)=>h+Math.abs(p-x)*0.65
 const y=3*Math.floor(Math.min(hill(18,42),hill(67,29),hill(385,45),hill(452,33),86)/3)
 r(x,y,3,108-y,'#a4cfc8')
 if(y<42)r(x,y,3,5,cream)
 const f=2*Math.round(38+7*Math.sin(x/36)+5*Math.sin(x/17))
 r(x,f,3,108-f,'#7dbba1')
 const b=2*Math.round(43+4*Math.cos(x/19))
 r(x,b,3,108-b,'#bfdf94')
}
for(let i=1;i<130;i++){
 const x=i*97%480,y=95+i*39%12
 r(x,y,2,1,i%4?'#86bc7b':cream)
}
for(const [x,y,s] of [[8,90,2],[29,99,3],[95,100,1],[366,95,2],[383,89,1],[464,96,3],[447,100,2]]){
 r(x-s,y-5*s,2*s,5*s,'#7a5739')
 for(let j=0;j<3;j++)for(let i=0;i<4;i++){
  const w=i+1+j,t=y-(16-4*j-i)*s
  r(x-w*s,t,w*s*2,s,ink);r(x-(w-1)*s,t,(w-1)*s,s,'#55a585')
 }
}
const panda=['..###....###..','.#####..#####.','.##wwwwwwww##.','.#wwwwwwwwww#.','.#ww##ww##ww#.','.#w###ww###w#.','.#w##wwww##w#.','.#wppw##wppw#.','..#wwwwwwww#..','...########...','..##wwwwww##..','..##wwwwww##..','..##########..']
stamp(39,45,4,panda,{'#':ink,w:cream,p:peach})
for(let i=0;i<3;i++){
 const x=395+i*2,y=85-i*14
 for(let k=0;k<7;k++){
 const w=3+Math.floor((3-Math.abs(k-3))*4)
 r(x+21-w,y+k*2,2*w,6,ink)
 }
 for(let k=0;k<7;k++){
 const w=2+(3-Math.abs(k-3))*4
 r(x+21-w,y+1+k*2,2*w,2,[mint,'#b3a2eb',peach][i])
 }
}
for(const [x,y] of [[101,36],[344,56],[425,40],[55,27],[374,32]]){
 r(x-4,y,10,2,'#ea8656');r(x,y-4,2,10,'#ea8656')
}
let x=117
for(const c of 'DAILY LLM'){
 if(c===' '){x+=11;continue}
 const glyph=letters[c].split(' ')
 stamp(x+1,28,5,glyph,{1:mint});stamp(x,25,5,glyph,{1:ink})
 x+=(glyph[0].length+1)*5
}
parts.push('<text x="240" y="78" font-family="monospace" font-weight="bold" font-size="8.6" letter-spacing="1.4" fill="#223e40" text-anchor="middle">LIVE INTERACTIVE AI ATLAS</text>')
writeFileSync(new URL('../.github/assets/atlas.svg',import.meta.url),`<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="324" viewBox="0 0 480 108" shape-rendering="crispEdges"><title>Daily LLM · Live interactive AI web atlas</title>${parts.join('\n')}</svg>\n`)

// Social preview uses a taller canvas with the same artwork.
const preview=`<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="640" viewBox="0 0 480 240">
<rect width="480" height="240" fill="#e6f5f1"/>
<g transform="translate(0 51)" shape-rendering="crispEdges">${parts.join('\n')}</g>
<rect y="159" width="480" height="81" fill="#bfdf94"/>
<g fill="${ink}" text-anchor="middle" font-family="monospace" font-size="8" letter-spacing="1.2">
<text x="240" y="34">1943  —  2027</text>
<text x="240" y="191" font-size="9.5" font-weight="bold">436 ENTRIES  /  EVOLUTION MAP  /  MINI GPT  /  X CARDS</text>
<text x="240" y="214">zkywsg.github.io/Daily-LLM</text>
</g></svg>\n`
writeFileSync(new URL('../.github/assets/social-preview.svg',import.meta.url),preview)

// High-contrast clickable web-app CTA pills for GitHub README hero.
function makeCta(label, urlText, arrow, filename) {
  return writeFileSync(
    new URL(`../.github/assets/${filename}`, import.meta.url),
    `<svg xmlns="http://www.w3.org/2000/svg" width="560" height="64" viewBox="0 0 560 64" role="img" aria-label="${label}">
  <rect x="2" y="2" width="556" height="60" rx="30" fill="${ink}" stroke="#0f1f20" stroke-width="2"/>
  <rect x="14" y="14" width="36" height="36" rx="18" fill="${mint}" fill-opacity="0.18"/>
  <circle cx="32" cy="32" r="7" fill="${mint}"/>
  <circle cx="32" cy="32" r="12" fill="none" stroke="${mint}" stroke-width="2" stroke-opacity="0.45"/>
  <text x="64" y="38" fill="${cream}" font-family="-apple-system,BlinkMacSystemFont,'PingFang SC','Segoe UI',sans-serif" font-size="18" font-weight="700" letter-spacing="0.4">${label}</text>
  <text x="506" y="37" fill="${mint}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="13.5" font-weight="600" text-anchor="end">${urlText}</text>
  <text x="530" y="39" fill="${cream}" font-family="system-ui,sans-serif" font-size="19" font-weight="700" text-anchor="middle">${arrow}</text>
</svg>\n`
  );
}
makeCta('在线网页 · 点击直接进入', 'zkywsg.github.io/Daily-LLM', '↗', 'open-webapp-zh.svg');
makeCta('LIVE WEB APP · CLICK TO OPEN', 'zkywsg.github.io/Daily-LLM', '↗', 'open-webapp-en.svg');
