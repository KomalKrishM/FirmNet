import numpy as np
import tensorflow as tf
import time
import copy
import pickle


def round_training(rounds,num_users,global_model,num_epochs,batch_size,no_stages,optimizer,mse):

  updated_weights = [0 for k in range(3)]
  for c in range(num_users):

    model = copy.deepcopy(global_model)
    
    data = np.load('data_client'+str(c)+'.npz')
    X_train = data["arr_0"];z_train = data["arr_1"]
    X_val = data["arr_2"];z_val = data["arr_3"]

    num_of_batches = X_train.shape[1]//int(batch_size)

    print('--------------------------------------------------------------')
    print(f'Round: {rounds+1:02} | user no: {c+1:02}')
    for epoch in range(int(num_epochs)):
      # optimizer.learning_rate=5e-4/(num_epochs+1)
      start_time = time.time()

      train_loss = training(model,num_of_batches,batch_size,X_train,z_train,optimizer,mse,no_stages)
      valid_loss = evaluate(model,X_val,z_val,mse,no_stages)

      end_time = time.time()
      
      epoch_mins, epoch_secs = epoch_time(start_time, end_time)
          
      print(f'\tEpoch: {epoch+1:02} | Epoch Time: {epoch_mins}m {epoch_secs}s')
      print(f'\t\tTrain Loss: {train_loss:} | Val. Loss: {valid_loss:}')

    updated_weights = np.add(updated_weights, model.get_weights())

  updated_weights = updated_weights/num_users
  global_model.set_weights(updated_weights[0],updated_weights[1],updated_weights[2])
  if (rounds+1) == 10:
    pickle.dump(global_model,open('round'+str(rounds+1),'wb'))
  elif (rounds+1) == 20:
    pickle.dump(global_model,open('round'+str(rounds+1),'wb'))
  elif (rounds+1) == 30:
    pickle.dump(global_model,open('round'+str(rounds+1),'wb'))
  elif (rounds+1) == 40:
    pickle.dump(global_model,open('round'+str(rounds+1),'wb'))
  elif (rounds+1) == 50:
    pickle.dump(global_model,open('round'+str(rounds+1),'wb'))
  return global_model

def training(model,num_of_batches,batch_size,X_train,z_train,optimizer,mse,no_stages):
  total_batch_loss = 0
  for batch in range(num_of_batches):    
    loss,gradients = grad_function(model, X_train[:,batch*batch_size:(batch+1)*batch_size],z_train[:,batch*batch_size:(batch+1)*batch_size],mse,no_stages)
    optimizer.apply_gradients(zip(gradients, [model.W1s_,model.W2s_,model.thetas_]))
    total_batch_loss += loss/no_stages  
  return total_batch_loss/(num_of_batches)

def evaluate(model,X_val,z_val,mse,no_stages):
  # val_batch_loss = 0
  # for batch in range(num_of_val_batches):
  z_hat_val = model.inference(X_val)#[:,batch*batch_size:(batch+1)*batch_size])
  val_batch_loss = mse(z_hat_val[no_stages],z_val)#[:,batch*batch_size:(batch+1)*batch_size])

  return val_batch_loss#/(num_of_val_batches)

def generate_sparse(n,p,pb):
  z = np.random.normal(loc=0,scale=1,size = (n,p)).astype(np.float32)*np.random.binomial(n=1, p=pb, size=[n,p]).astype(np.float32)
  return z

@tf.function
def shrink (input_, theta_):
    """
    Soft thresholding function with input input_ and threshold theta_.
    """
    theta_ = tf.maximum(theta_, 0.0 )
    return tf.sign(input_)*tf.maximum( tf.abs(input_) - theta_, 0.0 )

def loss_function(model,x,z,mse,no_stages):
  z_hat = model.inference(x)
  loss_across_each_stage = [mse(z,z_hat[i+1]) for i in range(no_stages)]
  return sum(loss_across_each_stage)#loss_across_each_stage,sum(loss_across_each_stage)

def grad_function(model,x,z,mse,no_stages):
  with tf.GradientTape() as tape:
    loss = loss_function(model,x,z,mse,no_stages)
    #loss_across_each_stage,loss = loss_function(model,x,z,mse,no_stages)
    gradients = tape.gradient(loss, [model.W1s_,model.W2s_,model.thetas_])
  return loss,gradients

def NMSE(z_hat,z,mse):
  return 10*np.log10(mse(z_hat,z)/mse(z,np.zeros([z.shape[0],z.shape[1]],dtype=np.float32)))


def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs  

def generate_data(m,n,no_train_ex,no_test_ex,ber_prob,snr,num_users,noise):
  A = np.random.normal(loc=0,scale=1/np.sqrt(m),size=(m,n)).astype(np.float32)
  A = A/np.linalg.norm(A,axis=0)

  z_train = generate_sparse(n,no_train_ex,ber_prob)

  x_train = A@z_train

  # x_noisy_train = np.empty([m,no_train_ex],dtype=np.float32)
  # for i in range(no_train_ex):
  #   noise_Std_Dev = np.sqrt(np.linalg.norm(z_train[:,i])**2/(10**(snr/10)))
  #   x_noisy_train[:,i][:,np.newaxis] = A@z_train[:,i][:,np.newaxis] + np.array(np.random.normal(loc=0,scale=noise_Std_Dev,size = (m,1)),dtype=np.float32)

  loc_data = x_train.shape[1]//num_users
  for c in range(num_users):
    # if noise==0:
    x_client = (x_train[:,c*loc_data:(c+1)*loc_data])
    # else :
    #   x_client = (x_noisy_train[:,c*loc_data:(c+1)*loc_data])
    z_client = (z_train[:,c*loc_data:(c+1)*loc_data])
    X_train = x_client[:,0:int(x_client.shape[1]*0.75)]
    Z_train = (z_client[:,0:int(z_client.shape[1]*0.75)])
    X_val = (x_client[:,int(x_client.shape[1]*0.75):])
    Z_val = (z_client[:,int(z_client.shape[1]*0.75):])
    np.savez('data_client'+str(c)+'.npz',X_train,Z_train,X_val,Z_val)

  z_test = generate_sparse(n,no_test_ex,ber_prob)
  x_test = A@z_test
  # x_noisy_test = np.empty([m,no_test_ex],dtype=np.float32)
  # for i in range(no_test_ex):  
  #   noise_Std_Dev = np.sqrt(np.linalg.norm(z_test[:,i])**2/(10**(snr/10)))
  #   x_noisy_test[:,i][:,np.newaxis] = A@z_test[:,i][:,np.newaxis] + np.array(np.random.normal(loc=0,scale=noise_Std_Dev,size = (m,1)),dtype=np.float32)
  
  return x_test,z_test,A#x_noisy_test,A

