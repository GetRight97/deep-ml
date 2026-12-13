import numpy as np
def distance(a, b):
    a = np.array(a)
    b = np.array(b)
    distance = np.sqrt(np.sum((a - b)**2))
    return distance

    

   
    
    
