import numpy as np
from argparse import ArgumentParser

parser = ArgumentParser(description='FirmNet')
parser.add_argument('--sparsity', type=int, default=20, help='number of non-zeros in the sparse vector')
parser.add_argument('--input_SNR', type=int, default=20, help='Input SNR')
args = parser.parse_args()

from data_gen import data_gen
input_SNR = args.input_SNR
sparsity = args.sparsity

# A state of randomness
seed = 80
print('seed: ', seed)
rng = np.random.RandomState(seed)

m = 70; n = 100;
# create the random matrix
D = rng.normal(0, 1/np.sqrt(m), [m, n])
numTrain = 10000; numTest = 1000
X_train, Y_train = data_gen_tf(D, input_SNR, sparsity/100, numTrain, rng)
X_test, Y_test = data_gen_tf(D, input_SNR, sparsity/100, numTest, rng)

Y_train = Y_train.numpy()
Y_test = Y_test.numpy()

# Support metric function
def support_metric(x, x_hat):
    num = np.intersect1d(x.nonzero()[0], x_hat.nonzero()[0]).shape[0]
    denom = max( x.nonzero()[0].shape[0], x_hat.nonzero()[0].shape[0] )
    return num/denom

def pes(x,x_est):
  d = []
  for i in range(x.shape[1]):
    s_x = np.where(x[:,i] != 0)
    s_x_est = np.where(x_est[:,i] != 0)
    M = max(np.sum(x[:,i] != 0),np.sum(x_est[:,i] != 0))  
    d.append((M - np.sum((x[:,i]!=0) * (x_est[:,i]!=0)))/M)
  return np.mean(d),np.std(d)

#%%
# retrieve the Signal from Y and D using firmNet using true ground truth
firmNet_lambda = 0.1 * 850
version = 0 # Regular firmNet implementation with normal cost function

learning_rate = 1e-4
numEpochs = 100
numLayers = 15
learning_decay = 0.004


net, train_err_list, valid_err_list  = firmNet_train(X_train, Y_train, D, firmNet_lambda, version, learning_decay , numEpochs, numLayers, learning_rate)

print('-'*20)

print('Epochs is ', numEpochs)
# print('learning decay is ', learning_decay)
print('Learned threshold is ', net.thr)
print('Learned gamma is ', net.gam)
print('learning_rate is ', learning_rate)


#%%    
# Sparse Estimation using firmNet (testing phase)
X_out, X_firmNet = firmNet_test(net, Y_test, D)
support_list = []
SNR_list = []

# X_new = X_firmNet[-1].cpu().numpy()
# X_out = X_new.T

MMSE = 0
N_test = Y_test.shape[1]
for i in range(N_test):
    support_list.append(support_metric(X_test[:, i], X_out[:, i]))
    err = np.linalg.norm(X_out[:, i] - X_test[:, i])
    # MMSE += 20*np.log(err/np.linalg.norm(X_test[:, i]))
    RSNR = 20*np.log10(np.linalg.norm(X_test[:, i])/err)
    SNR_list.append(RSNR)

SNR_list_firmNet = np.array(SNR_list)
support_list_firmNet = np.array(support_list)

PES_mean, PES_std = pes(X_test, X_out)

# print('Total MMSE', MMSE/N_test)
print('Input SNR is', input_SNR)
print('Testing: my firmNet avg SNR is ', np.mean(SNR_list_firmNet))
print('Testing: my firmNet std deviation in SNR is ', np.std(SNR_list_firmNet))
print('Testing: my firmNet peak SNR is ', np.max(SNR_list_firmNet))

print('Testing: my firmNet avg PES is ', PES_mean)
print('Testing: my firmNet std deviation in PES is ', PES_std)
# print('Testing: my firmNet peak PES is ', 1 - np.max(support_list_firmNet))
print('-'*40)



# fig, ax = plt.subplots(1)
# ax.plot(train_err_list)
# plt.show()

# for i in range(len(valid_err_list)):
#     valid_err_list[i] = valid_err_list[i].detach().cpu().numpy()
# fig, ax = plt.subplots(1)
# ax.plot(valid_err_list)
# plt.show()

plt.figure()
markerline1, stemlines, baseline = plt.stem(range(100),X_test[:,25],markerfmt ='D',label='original')
markerline, stemlines, baseline = plt.stem(range(100),X_out[:,25],markerfmt ='*',label='firmNet')
markerline1.set_markerfacecolor('none')
plt.xlabel('Sparse coefficient index')
plt.ylabel('AMPLITUDE')
plt.title('Estimated vs Original ip snr {}dB'.format(input_SNR))
plt.legend()
plt.savefig('figures/FirmNet_LISTA with {} sparse and snr {} dB.png'.format(sparsity, input_SNR))
plt.show()

# fig, ax = plt.subplots(1)
# ax.stem(X_out[:, 7])

# fig, ax = plt.subplots(1)
# ax.stem(X_test[:, 7])

#%% Layer wise performance

SNR_layer_list = np.zeros([numLayers, 1])
support_layer_list = np.zeros([numLayers, 1])

for i in range(N_test):
    # Layer wise performance comparison

    for l in range(numLayers):
        X_out = X_firmNet[l].cpu().numpy().T
        err = np.linalg.norm(X_out[:, i] - X_test[:, i])
        # MMSE += 20*np.log10(err)
        RSNR = 20*np.log10(np.linalg.norm(X_test[:, i])/err)
        SNR_layer_list[l] += RSNR
        support_layer_list[l] += support_metric(X_test[:, i], X_out[:, i])

SNR_layer_list /= N_test
support_layer_list /= N_test

fig, ax = plt.subplots(1)
ax.plot(SNR_layer_list)
plt.show()

fig, ax = plt.subplots(1)
ax.plot(support_layer_list)
plt.show()