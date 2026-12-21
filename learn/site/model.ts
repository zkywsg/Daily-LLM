// The original course demo and this site share one trained model and inference engine.
type Model = { chars: string[] }
type Engine = {
  load(model: Model): {
    encode(s: string): number[]
    forward(ids: number[]): {attn:number[][][][]; lens:number[][]; logits:number[]}
  }
  softmax(values:number[]):number[]
  ablate(model:Model,off:{layer:number;head:number}[]):Model
}
declare global {
  interface Window { MODEL:Model; MiniGPT:Engine }
}
export const weights=window.MODEL
export const {load,softmax,ablate}=window.MiniGPT
