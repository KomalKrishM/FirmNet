import tensorflow as tf
import numpy as np

def data_gen_tf(D, snr, k, p, rng):

  x = rng.normal(0,1,(n,p))*rng.binomial(1,k,(n,p))
  
  y = D@x 
  y = tf.convert_to_tensor(y,dtype=tf.float32)
  noise_Std_Dev = tf.math.reduce_std(y, axis=[0])*(10**(-snr/20))
  noise = rng.normal(0,noise_Std_Dev,y.shape)
  y = y + noise

  return x, y