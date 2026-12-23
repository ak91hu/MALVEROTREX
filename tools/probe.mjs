import { chromium } from 'playwright';
const mac = process.platform === 'darwin';
const sets = mac ? { metal: ['--enable-unsafe-webgpu', '--enable-gpu', '--ignore-gpu-blocklist'] } : {
  swiftshader: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
  vulkan: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist', '--disable-vulkan-surface'],
};
for (const [n, args] of Object.entries(sets)) for (const channel of ['chromium', 'chrome']) {
  try {
    const b = await chromium.launch({ headless: true, channel, args });
    const p = await b.newPage(); await p.goto('http://localhost:8099/');
    const r = await p.evaluate(async () => {
      const a = await navigator.gpu?.requestAdapter(); if (!a) return { gpu: !!navigator.gpu, adapter: false };
      const d = await a.requestDevice(); const N = 1024;
      const t = d.createTexture({ size: [N, N], format: 'rgba16float', usage: 16 });
      const m = d.createShaderModule({ code: `@vertex fn v(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{return vec4f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.,0,1);} @fragment fn f(@builtin(position) p:vec4f)->@location(0) vec4f{var a=p.xy; for(var i=0;i<200;i++){a=sin(a*1.1+vec2f(f32(i)));} return vec4f(a,0,1);}` });
      const pl = d.createRenderPipeline({ layout: 'auto', vertex: { module: m }, fragment: { module: m, targets: [{ format: 'rgba16float' }] } });
      const t0 = performance.now();
      for (let k = 0; k < 10; k++) { const e = d.createCommandEncoder(); const q = e.beginRenderPass({ colorAttachments: [{ view: t.createView(), loadOp: 'clear', storeOp: 'store' }] }); q.setPipeline(pl); q.draw(3); q.end(); d.queue.submit([e.finish()]); }
      await d.queue.onSubmittedWorkDone();
      return { vendor: a.info.vendor, arch: a.info.architecture, desc: a.info.description, ms: Math.round(performance.now() - t0), cores: navigator.hardwareConcurrency };
    });
    console.log('PROBE', process.platform, n, channel, JSON.stringify(r)); await b.close();
  } catch (e) { console.log('PROBE', process.platform, n, channel, 'FAIL', String(e).split('\n')[0]); }
}
