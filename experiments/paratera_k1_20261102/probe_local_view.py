from pathlib import Path
import importlib.util,torch,numpy as np,mujoco,json,hashlib
base=Path('/Users/lcs/Code/dribble_training/artifacts/paratera_k1/2026-11-02_23-31-58_course_k1_reference_seed42/step17000')
spec=importlib.util.spec_from_file_location('refsim',base/'sim2sim_reference.py');s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
p=s.get_robot_preset('k1');model=mujoco.MjModel.from_xml_path(p['model_path']);model.opt.timestep=.005
default,kp,kd=s.configure_robot(model,p);policy=torch.jit.load(str(base/'exported/exported_policy_k1.pt'))
assert policy(torch.zeros(1,690)).shape==(1,20)
results=[]
for command in [[0,0,0],[.5,0,0]]:
 data=mujoco.MjData(model);data.qpos[:]=np.r_[p['init_pos'],p['init_rot'],default];mujoco.mj_forward(model,data)
 history=np.zeros(690,dtype=np.float32);actions=np.zeros(20);fall=None
 for it in range(4000):
  if it%4==0:
   quat=data.sensor('orientation').data[[1,2,3,0]]
   obs=s.make_actor_observation(p,data.qpos[7:],data.qvel[6:],default,data.sensor('angular-velocity').data,s.quat_rotate_inverse(quat,np.array([0.,0.,-1.])),command,actions)
   history=np.roll(history,-69);history[-69:]=obs
   actions=np.clip(policy(torch.tensor(history)).detach().numpy().squeeze(0),-100,100)
  target=default+.25*actions[p['isaac_to_mujoco_idx']]
  data.ctrl[:]=np.clip(kp*(target-data.qpos[7:])-kd*data.qvel[6:],model.actuator_ctrlrange[:,0],model.actuator_ctrlrange[:,1]);mujoco.mj_step(model,data)
  if fall is None and data.qpos[2]<.25:fall=round(data.time,3)
  assert np.isfinite(data.qpos).all()
 results.append({'command':command,'seconds':data.time,'first_root_below_025m_s':fall,'final_root_z':float(data.qpos[2])})
report={'source_commit':'109ae12c','step':17000,'policy_sha256':hashlib.sha256((base/'exported/exported_policy_k1.pt').read_bytes()).hexdigest(),'nominal_test':'explicit PD, training nominal parameters, no randomized actuator delay or domain randomization','results':results}
(base/'local_probe.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
