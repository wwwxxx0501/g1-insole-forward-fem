const {chromium}=require('playwright'),assert=require('node:assert/strict')
;(async()=>{
  const browser=await chromium.launch({args:['--no-sandbox','--enable-unsafe-swiftshader','--use-angle=swiftshader']})
  try{
    const p=await browser.newPage({viewport:{width:1440,height:900}})
    p.setDefaultTimeout(15000)
    const errors=[]
    p.on('pageerror',e=>errors.push(e.message))
    p.on('console',e=>{if(e.type()==='error')errors.push(e.text())})
    const url=process.env.STUDIO_URL||'http://127.0.0.1:8765/'
    const capture=name=>p.screenshot({path:'runs/studio-'+name+'.png'})
    // Expose the rig in the test browser only.
    await p.route('**/ui.js',async route=>{
      const response=await route.fetch()
      await route.fulfill({response,body:(await response.text())+`
        window.audit=()=>({
          attached:links.every(link=>link.children.length>0)&&arm.visible,
          joints:jointSamples.length,
          errors:frames.filter(f=>jointSamples.some(s=>s[0]===f[0])).map(f=>{
            const tool=kinematics(jointsAt(f[0]))
            const shift=V(0,(f[4][1]-f[4][0])/2,0).applyQuaternion(tool.q)
            return tool.pos.add(shift).distanceTo(V().fromArray(f[3]))
          })
        })
      `})
    })
    await p.goto(url)
    await p.waitForSelector('#loading',{state:'hidden'})
    await capture('main')
    await p.click('#detail')
    await capture('detail')
    await p.click('#explode')
    await p.waitForSelector('#layerKey')
    await capture('layers')
    await p.click('#arm')
    await p.waitForSelector('#arm.chosen')
    assert((await p.evaluate(()=>window.audit())).attached)
    await capture('arm')
    await p.click('#actionTab')
    await p.waitForSelector('#detail.chosen')
    await p.click('#graspTab')
    await p.click('#fit')
    await p.setViewportSize({width:390,height:844})
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=390&&document.querySelector('.views').getBoundingClientRect().right<document.querySelector('.tools').getBoundingClientRect().left))
    await capture('mobile')
    if(process.env.REPLAY_ID){
      await p.setViewportSize({width:1440,height:900})
      await p.goto(url+'?view=arm#'+process.env.REPLAY_ID)
      await p.waitForSelector('#arm.chosen')
      await p.waitForFunction(()=>document.getElementById('mode').textContent==='求解回放')
      const {attached,joints,errors}=await p.evaluate(()=>window.audit())
      console.log({attached,joints,samples:errors.length,peak_mm:Math.max(...errors)})
      assert(attached&&errors.length>1&&Math.max(...errors)<.01)
      await p.click('#detail')
      await p.click('#prev')
      await capture('replay')
    }
    assert.deepEqual(errors,[])
    console.log('PASS')
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
