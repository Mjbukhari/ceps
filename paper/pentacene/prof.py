import time,sys
sys.argv=['x']; src=open('desc2.py').read().split("if __name__")[0]
t0=time.time(); exec(src); print('setup',time.time()-t0)
import cProfile,pstats
cProfile.run("work(t['P'][5])",'pr.out'); pstats.Stats('pr.out').sort_stats('cumtime').print_stats(12)
