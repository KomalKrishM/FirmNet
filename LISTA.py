import tensorflow as tf
import numpy as np

from utils import*
#from utils.tf import shrink

class LISTA(object):

  def __init__(self, A, T, lam):

    self._A = A.astype(np.float32)
    self._T = T
    self._lam = lam
    self.M   = self._A.shape[0]
    self.N   = self._A.shape[1]

    self.L = (1.001 * np.linalg.norm(A, ord=2)**2).astype(np.float32)

    self.setup_layers()

  def setup_layers(self):

    W1 = (np.transpose(self._A) / self.L).astype(np.float32)
    W2 = np.eye(self.N, dtype=np.float32) - np.matmul(W1, self._A)

    W1s = tf.matmul(tf.eye(self.N,self.N,batch_shape=[self._T],dtype=tf.dtypes.float32),W1)
    W2s = tf.matmul(tf.eye(self.N,self.N,batch_shape=[self._T],dtype=tf.dtypes.float32),W2)
    theta = tf.ones([self._T,1],dtype=tf.dtypes.float32)*(self._lam / self.L)
    
    self.W1s_ = tf.Variable(initial_value=W1s)
    self.W2s_ = tf.Variable(initial_value=W2s)
    self.thetas_ = tf.Variable(initial_value=theta)

  def inference(self, y_):
    xhs_  = [] # collection of the regressed sparse codes

    batch_size = y_.shape[1]
    xh_ = tf.zeros(shape=(self.N, batch_size), dtype=tf.dtypes.float32)
    xhs_.append(xh_)

    for t in range(self._T):

        By_ = tf.matmul(self.W1s_[t], y_)
        xh_ = shrink(tf.matmul(self.W2s_[t], xh_) + By_, self.thetas_[t])
        xhs_.append(xh_)

    return xhs_





class LISTA(tf.keras.layers.Layer):
    def __init__(self, m, n, Dict, numIter, alpha, device):
        super(LISTA, self).__init__()
        self._W = nn.Linear(in_features = m, out_features = n, bias=False)
        self._S = nn.Linear(in_features = n, out_features = n,
                            bias=False)

        self.thr = nn.Parameter(torch.rand(numIter + 1,1), requires_grad=True)
        self.gam = nn.Parameter(torch.rand(numIter + 1,1), requires_grad=True)
        self.numIter = numIter
        self.A = Dict
        self.alpha = alpha
        self.device = device
        
    # custom weights initialization called on network
    def build(self):
        A = self.A
        alpha = self.alpha
        S = torch.from_numpy(np.eye(A.shape[1]) - (1/alpha)*np.matmul(A.T, A))
        S = S.float().to(self.device)
        B = torch.from_numpy((1/alpha)*A.T)
        B = B.float().to(self.device)
        
        thr = torch.ones(self.numIter+1, 1) * 0.1 / alpha
        gam = torch.ones(self.numIter+1, 1) * 3 *  alpha
        
        self._S.weight = nn.Parameter(S)
        self._W.weight = nn.Parameter(B)
        self.thr.data = nn.Parameter(thr.to(self.device))
        self.gam.data = nn.Parameter(gam.to(self.device))


    def forward(self, y):
        x = []
        d = torch.zeros(y.shape[0], self.A.shape[1], device = self.device)
            
        for iter in range(self.numIter):
            d = firm_thr(self._W(y) + self._S(d), self.thr[iter], self.gam[iter])
            x.append(d)
        return x