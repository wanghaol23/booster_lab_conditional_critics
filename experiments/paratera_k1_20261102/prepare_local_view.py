from pathlib import Path
import ast,subprocess,xml.etree.ElementTree as ET,json,re
import yaml
course=Path('/Users/lcs/Code/booster_lab_course_k1')
refrepo=Path('/Users/lcs/Code/booster_lab')
base=Path('/Users/lcs/Code/dribble_training/artifacts/paratera_k1/2026-11-02_23-31-58_course_k1_reference_seed42/step17000')
asset=base/'assets/booster_k1';asset.mkdir(parents=True,exist_ok=True)
def read(p):return subprocess.check_output(['git','-C',str(refrepo),'show','109ae12c:'+p])
for name in ['K1_serial.xml','K1_serial.urdf']:(asset/name).write_bytes(read('legged_lab/assets/booster_k1/'+name))
meshes=set()
for name in ['K1_serial.xml','K1_serial.urdf']:
 for m in ET.fromstring((asset/name).read_bytes()).iter('mesh'):
  value=m.get('file') or m.get('filename')
  if value:meshes.add(Path(value).name)
(asset/'meshes').mkdir(exist_ok=True)
for name in meshes:(asset/'meshes'/name).write_bytes(read('legged_lab/assets/booster_k1/meshes/'+name))
# Parse only trusted, locally captured configuration; allow tuple tags, not Python objects.
class ConfigLoader(yaml.SafeLoader):pass
ConfigLoader.add_constructor('tag:yaml.org,2002:python/tuple',lambda loader,node:tuple(loader.construct_sequence(node)))
document=yaml.compose((course/'experiments/paratera_k1_20261102/train_env.yaml').read_text())
scene_node=next(v for k,v in document.value if k.value=='scene')
robot_node=next(v for k,v in scene_node.value if k.value=='robot')
robot=yaml.load(yaml.serialize(robot_node),Loader=ConfigLoader); actuators=list(robot['actuators'].values())
xml=ET.parse(asset/'K1_serial.xml').getroot()
names=[e.get('joint') for e in xml.find('actuator')]
# Read preset literal from the existing runner, retaining mappings and observation layout.
source=(course/'legged_lab/scripts/sim2sim.py').read_text();tree=ast.parse(source)
func=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_robot_preset')
assignment=next(n for n in func.body if isinstance(n,ast.Assign))
preset=ast.literal_eval(next(v for k,v in zip(assignment.value.keys,assignment.value.values) if ast.literal_eval(k)=='k1'))
preset['model_path']=str(asset/'K1_serial.xml')
preset['stiffness']={};preset['damping']={}
for key in ['effort_limit_sim','armature']:preset[key]=[]
def param(a,key,name):
 v=a[key]
 return next(vv for pattern,vv in v.items() if re.fullmatch(pattern,name)) if isinstance(v,dict) else v
for name in names:
 a=next(a for a in actuators if any(re.fullmatch(pattern,name) for pattern in a['joint_names_expr']))
 preset['stiffness'][name]=param(a,'stiffness',name)
 preset['damping'][name]=param(a,'damping',name)
for key in ['effort_limit_sim','armature']:
 for idx in preset['mujoco_to_isaac_idx']:
  name=names[idx];a=next(a for a in actuators if any(re.fullmatch(pattern,name) for pattern in a['joint_names_expr']))
  preset[key].append(param(a,key,name))
(base/'preset.json').write_text(json.dumps(preset,indent=2)+'\n')
lines=source.splitlines(keepends=True)
replacement='''def get_robot_preset(robot_type):
    import json
    if robot_type.lower() != "k1":
        raise ValueError("This frozen runner is for the Paratera K1 reference")
    return json.loads((Path(__file__).resolve().parent / "preset.json").read_text())
'''
lines[func.lineno-1:func.end_lineno]=[replacement]
(base/'sim2sim_reference.py').write_text(''.join(lines))
print(base)
