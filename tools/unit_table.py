from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
rows=[
 ('外部位姿、球半径、位移、快照','m','mm','×1000','runtime/api.inl、core/native.cu；球半径来自 ContactTarget'),
 ('形函数梯度 / 体积 / 模量','1/m、m³、Pa','1/mm、mm³、MPa','×0.001 / ×1e9 / ×1e−6','core/native.cu load_arrays'),
 ('面积权重 / IPC γ','m² / 1e12 Pa/m','mm² / 1000 MPa/mm','×1e6 / ×1e−9','core/native.cu、units.cuh'),
 ('势垒有效间距','5e−6 m','0.005 mm','×1000','sphere.cuh、state.cuh、energy_only.cu'),
 ('修复目标间距、法线分母保护','2.5e−6、1e−20 m','0.0025、1e−17 mm','×1000','state.cuh repair_columns'),
 ('预测近场阈值、裁剪范围','5 / 20 / 2.2 µm；1–4 µm；±50 µm','0.005 / 0.020 / 0.0022；0.001–0.004；±0.05 mm','×1000（从 m）','state.cuh predictor'),
 ('面积权和分母保护','1e−30 m²','1e−24 mm²','×1e6','state.cuh correct'),
 ('位移限幅、方向分母、上步行程分母','2e−4、1e−30、1e−12 m','0.2、1e−27、1e−9 mm','×1000','iteration.cuh scale_search、state.cuh begin_frame'),
 ('足印半径和过渡带','8、2 mm（离线以 m 计算）','相同','无量纲足印缓存复用','tools/export_mesh.py'),
 ('对角正则与主元阈值','120 N/m、600 /m、1e−15 N/m','0.12 N/mm、0.6 /mm、1e−18 N/mm','÷1000','state.cuh status、mg.cu block_lu'),
 ('能量裕度','1e−14 × 130000 Pa × 总体积 m³','1e−14 × 0.13 MPa × 总体积 mm³','能量 ×1000','core/native.cu allowance'),
 ('三角面退化阈值','1e−35 m²；1e−30 / 1e−40 m⁴','1e−29 mm²；1e−18 / 1e−28 mm⁴','×1e6；×1e12','triangle_certificate.cu'),
 ('CCD 对应半径²','m²','mm²','×1e6','ccd.cu'),
 ('接触压力、力矩','Pa、N·m','MPa、N·mm','×1e−6、×1000','runtime/api.inl'),
 ('磁感应强度','0.08 T，1e−7 和 4π×1e−7','同左','V/r³ 与形变梯度无量纲','dipole.cuh'),
 ('宏观阈值与纯数','3e−4、0.003、1e−4 N；0.05、0.001、0.8、1.5、0.25、0.5','同左','力保持 N；比值无量纲','state.cuh、iteration.cuh、mg.cu'),
]
text=['# SI 至 U1 量纲审计','','公式按 m→mm、Pa→MPa 换算。对外位姿和快照用 SI。','','|量|SI|U1|换算|实现|','|---|---|---|---|---|']+['|'+'|'.join(v)+'|' for v in rows]
text+=['','## 自有源码字面量索引','','每行列出去重后的数值字面量。索引、维度、掩码、整型上限和无量纲系数维持原值。第三方单头库和冻结 Python 副本各有独立哈希。','']
pat=re.compile(r'(?<![\w.])(?:0[xX][\da-fA-F]+[uUlL]*|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fFlLuU]*)(?!\w)')
for base in ['cpp','apps','tests']:
 for p in sorted((root/base).rglob('*')):
  if p.suffix not in ('.cu','.cuh','.cpp','.hpp','.h','.inl'):continue
  text+=['### '+p.relative_to(root).as_posix(),'','|行号|数值|','|---:|---|']
  for i,line in enumerate(p.read_text().splitlines(),1):
   ts=list(dict.fromkeys(pat.findall(line.split('//')[0])))
   if ts:text.append(f"|{i}|"+'、'.join(ts)+'|')
  text.append('')
path=root/'docs/si_to_u1_table.md';path.parent.mkdir(exist_ok=True);path.write_text('\n'.join(text)+'\n')

