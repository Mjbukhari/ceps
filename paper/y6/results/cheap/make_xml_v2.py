import json, sys, openmm as mm
K=json.load(open(sys.argv[1]))['k_kcal']
s=mm.XmlSerializer.deserialize(open('/mnt/project-files/y6-kaggle/y6-film-md/y6_one.xml').read())
links=[(17,16,15,14),(32,33,46,47)]
tf=[f for f in s.getForces() if isinstance(f,mm.PeriodicTorsionForce)][0]; z=0
for i in range(tf.getNumTorsions()):
    a,b,c,d,n,ph,k=tf.getTorsionParameters(i)
    if any({b,c}=={l[1],l[2]} for l in links): tf.setTorsionParameters(i,a,b,c,d,n,ph,0); z+=1
for l in links:
    for n,k in zip((1,2,3,4),K): tf.addTorsion(*l,n,0,k*4.184)
print('zeroed',z,'Sage terms; added',4*len(links),'fitted terms with k (kcal/mol)',[round(x,3) for x in K])
open(sys.argv[2],'w').write(mm.XmlSerializer.serialize(s))
