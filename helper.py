import numpy as np
import h5py
import pyreadr
import matplotlib.pyplot as plt
import pandas as pd



# First lets create the random mini_batches with each one size = batch_size

def random_mini_batches(X,Y,mini_batch_size=64,seed=0):


    np.random.seed(seed)  # to get similar datset during experimenting for mini batches each time 
    m = X.shape[1] # total no of example in the dataset 
    mini_batches = []

    permute = np.random.permutation(m) # generate random list of m numbers

     # rearranging the X and Y using the slicing and permute index list 
    X_shuffled = X[:,permute]       
    Y_shuffled = Y[:,permute].reshape((1,m))  # here use reshape because some time slicing conver (1,m) to (m,)


    mbs = mini_batch_size
    mini_batches_count = m // mbs 
    for i in range(0,mini_batches_count):

        mini_x = X_shuffled[: , i*mbs : (i+1)*mbs]
        mini_y = Y_shuffled[: , i*mbs : (i+1)*mbs]

        mini_batches.append((mini_x,mini_y))


    # if mini_batch_size is not a factor of m thatn there are some example remain at last 
    
    if m%mini_batch_size != 0:
        mini_x = X_shuffled[: , mini_batches_count*mbs:]
        mini_y = Y_shuffled[: , mini_batches_count*mbs:]

        mini_batches.append((mini_x,mini_y))

    return mini_batches



# L layer neurtal net ------------------------------------------------------------------------------

def initialize_parameter(layer_dims):
    """ Initializing the parameters that depend on the how the arch of the model we choose 

    layer_dims is contain the number of nodes in the each layer and 
        - layer_dims[0] is the input layer features 
    
        Example for two layer netwrok our layer_dims = [n_x,n_h,n_y]  
    
    X - It is the input feature vector 

    what we did in the initialize parameter 
        - parameters dictionary contain the all the vector (W1,b1,W2,b2- - - -Wl,bl)

        - all W parameter are randomelly intialize 
        
    """
    np.random.seed(42)
    parameters = {}

    for i in range(1,len(layer_dims)):
        parameters["W" + str(i)] = np.random.randn(layer_dims[i],layer_dims[i-1])*np.sqrt(1 / layer_dims[i-1])
        parameters["b" + str(i)] = np.zeros((layer_dims[i],1))

    return parameters



def activation(Z,act="sigmoid"):
    """ activation to calculate the activation the vector Z 

    we use sigmoid (last layer ) and tanh (on hidden layers )

    It take input Z and type of activation and return based on the activation selected 
    
    """
    if act == "sigmoid":
        return  1 / (1 + np.exp(-Z))
    elif act == "tanh":
        return np.tanh(Z)



def forward_propogation(X,params):

    """ Forward Prapogation 
    
    X - input feature vector
    params - initialize parameter vector that contain W1,b1 to Wl,bl

    Here , We calculate ?
        - Z1 to Zl 
        - A1 to Al

        store all values in the cache 

    """

    # define empty cache dictionary 
    cache = {}
    # calculate the layer using params 
    l = (len(params) // 2) + 1

    # set A0 as it is equal to X input feature 
    cache["A0"] = X 

    # iterate l-1(exclusive) time because ithese are hidden layer that use tanh activation 
    for i in range(1,l-1):
        cache["Z" + str(i)]  = np.dot(params["W" + str(i)],cache["A" + str(i-1)]) + params["b" + str(i)]
        cache["A" + str(i)] = activation(cache["Z" + str(i)],act="tanh")


    # apply the sigmoid to the last layer and find Wl , bl
    cache["Z" + str(l-1)]  = np.dot(params["W" + str(l-1)],cache["A" + str(l-2)]) + params["b" + str(l-1)]
    cache["A" + str(l-1)] = activation(cache["Z" + str(l-1)],act="sigmoid")

    return cache



def backward_propagation(X,Y,cache,params):

    """ Backward Propagation 

    X - input feature vector
    Y - labels
    cache - contain forward propagation resutl A0,Z1,A1,Z1 ----Zl,Al
    params - initialize parameter vector that contain W1,b1 to Wl,bl


    what we did here ?
        we calculate the gradient dZ1,dW1,db1 --- dZl,dWl,dbl that use to update parameters 

    """

    # the number of examples in the train dataset
    m = X.shape[1]  
    # number of layers
    l = (len(params)//2) + 1

    # grad to store the gradients 
    grads = {}

    # gradient calcuation for the last value because it uses the sigmoid activation
    grads["dZ" + str(l-1)] = cache["A" + str(l-1)] - Y
    grads["dW" + str(l-1)] = (1/m) * np.dot(grads["dZ"+str(l-1)],cache["A"+str(l-2)].T)
    grads["db" + str(l-1)] = (1/m) * np.sum(grads["dZ" + str(l-1)],axis=1,keepdims=True)

    # gradient calculation for rest uses the tanh activation
    for i in range(l-2,0,-1):
        grads["dZ" + str(i)] = np.dot(params["W"+str(i+1)].T,grads["dZ"+str(i+1)]) * (1 - np.power(cache["A" + str(i)],2))
        grads["dW" + str(i)] = (1/m) * np.dot(grads["dZ"+str(i)],cache["A"+str(i-1)].T)
        grads["db" + str(i)] = (1/m) * np.sum(grads["dZ" + str(i)],axis=1,keepdims=True)

    return grads




def update_parameters(params,grads,learning_rate=0.01):
    """ Update Parameters

    params - initialize parameter vector that contain W1,b1 to Wl,bl
    grads - contain the dZ1,dW1,db1 --- dZl,dWl,dbl
    learnig_rate value of alpha determine teh size of step in the gradien descent 


    """

    # number of layers
    l = len(params) // 2

    # paremeter updation 
    for i in range(1,l+1):
        params["W" + str(i)] -= learning_rate * grads["dW" + str(i)]
        params["b" + str(i)] -= learning_rate * grads["db" + str(i)]

    return params



def cost(Y_pred,Y):

    """ cost function 

    It is use to calculate the cost of the function 
    - that helps to see the progress of learning like we want ot decrese the cost as much as possible the altimate goal !
    """

    m = Y.shape[1]
    epsilon = 1e-15
    Y_pred = np.clip(Y_pred, epsilon, 1 - epsilon)

    log_prob = np.multiply(Y,np.log(Y_pred)) + np.multiply(1-Y,np.log(1-Y_pred))
    cost = -(1/m) * np.sum(log_prob)

    return float(np.squeeze(cost))


def model_n(X,Y,layer_dims,history,iteration=1000,learning_rate=0.01,log=True,log_density=100):

    """ Model 

    combine all the steps to get a model that run the learning 
    """

    # initialize the parameters 
    params = initialize_parameter(layer_dims)

    # store the history 
    cost_log = []

    # iterate over 
    for i in range(0,iteration):

        cache = forward_propogation(X,params)
        grads = backward_propagation(X,Y,cache,params)
        params = update_parameters(params,grads,learning_rate)    

        # find the predction from the cache contain in the last layer Al
        Y_pred = cache["A" + str(len(layer_dims)-1)]

        # calculate the cost
        c = cost(Y_pred,Y);
        # append the cost to cost_log
        cost_log.append(c)
        # print the cost based on the learning 
        if i%log_density == 0 :
            print(f"cost after {i} iteration: {c}")

    # if loggin is enable store it 
    if log == True:
        history[(learning_rate,iteration)] = cost_log

    return params





# visualiztion helpers  ------------------------------------------------------------

def visulaize(logs,step=1,xlim=3000):
    """
        - logs is dictionary contain key: (learning_rate,iteration) value: cost_logs[] 
    """
    fig, ax = plt.subplots(figsize=(12,8))

    for lr, costs in logs.items():
        x = np.arange(len(costs)) * step
        ax.plot(x, costs, label=f"lr = {lr}")

    ax.set_xlim(0, xlim)
    ax.set_title("Cost vs. Iterations by Learning Rate")
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Cost")
    ax.legend() 
    ax.grid(True, alpha=0.1)
    plt.show()



def predict_planar(X,params):
    """  For checking the accuracy on the dataset """
    cache = forward_propogation(X,params)
    A2 = cache["A" + str(len(params)//2)]

    prediction = A2 > 0.5

    return prediction





# Load dataset -------------------------------------------------------------------------------------------------------------------------

def load_planar_dataset():
    # so as pandas does not read directly .rds file i use pyreadr library to read the data from the file .
    data = pyreadr.read_r('./datasets/planar_dataset.rds')

    # when i print the data i found it has format of orderedDict with None as key to another dictionry of actual data 
    print(f'.rds data type: {type(data)}')
    print(data)

    # so, here i take data in desired np array format using .column_stack and .array 
    X = np.column_stack((data[None]['x1'],data[None]['x2']))
    Y = np.array(data[None]['y'])

    print(f'X type : {type(X)}')
    print(f'X shape: {X.shape}')
    print(f'Y type : {type(Y)}')
    print(f'Y shape: {Y.shape}')

    # as i need data in (n_x, m) where n_x is the total input_fetures and the m is the no of examples 
    # so in this dataset we have two feature x1 and x2 ,  400 exmaples we can it from the shape 
    # also the Y shape is (1,m) 

    X = X.T
    Y = Y.reshape(1,-1)

    print(f'New X shape: {X.shape}')
    print(f'New Y shape: {Y.shape}')

    return X,Y



def load_cat_dataset():
    # loading data from the h5py catvnonvat dataset 
    train_data = h5py.File('/home/lavkush/Learning/AI-ML-DL-RL/deep-learning/Neural Networks/datasets/catvnoncat/train_catvnoncat.h5','r')
    test_data = h5py.File('/home/lavkush/Learning/AI-ML-DL-RL/deep-learning/Neural Networks/datasets/catvnoncat/test_catvnoncat.h5','r')

    # print("train: " , train_data['train_set_x'].shape)
    # print("test: ", test_data['test_set_x'].shape)

    # #train:  (209, 64, 64, 3)
    # test:  (50, 64, 64, 3)

    # as we see the shape of data we need to convert it into ( nx,m) shape so nx = 209*64*64*3 (known as input features ) mean one dimension array similar for test set and m is the no of examples 

    # for train_data
    train_set_x = np.array(train_data['train_set_x'][:],dtype=float)
    train_set_y = np.array(train_data['train_set_y'][:],dtype=float)

    train_set_x = train_set_x.reshape(train_set_x.shape[0],-1).T
    train_set_y = train_set_y.reshape(train_set_y.shape[0],-1).T

    # similar for test_data
    test_set_x = np.array(test_data['test_set_x'][:],dtype=float)
    test_set_y = np.array(test_data['test_set_y'][:],dtype=float)

    test_set_x = test_set_x.reshape(test_set_x.shape[0],-1).T
    test_set_y = test_set_y.reshape(test_set_y.shape[0],-1).T

    print("train_set_x: " , train_set_x.shape)
    print("train_set_y: ", train_set_y.shape)

    print("test_set_x: " , test_set_x.shape)
    print("test_set_y: ", test_set_y.shape)
    
    train_set_x = train_set_x/255
    test_set_x = test_set_x/255
    return train_set_x,train_set_y,test_set_x,test_set_y


def load_football_dataset():
    """ 
    Load the Football data set from the footbal.csv file in the dataset folder 
    - split the dataset in train and test
    - reshape teh numoy array to vectorized form so we feed directly to neural net .
    """
    data = pd.read_csv("/home/lavkush/Learning/AI-ML-DL-RL/deep-learning/Neural Networks/datasets/Football.csv")

    X = data[['x_1','x_2']].to_numpy(dtype=float)
    Y = data['Caught'].str.strip().str.lower().map({'yes': 1.0, 'no': 0.0}).to_numpy(dtype=float)

    # create a array random index values from 0 to m
    m = X.shape[0]
    indices = np.random.permutation(m)

    # find the 80% of the m 
    split_ind = int(0.8*m)
    train_ind , test_ind = indices[:split_ind] , indices[split_ind:]

    # put all the value in the data prameters using the train_ind and test_ind

    train_X = X[train_ind].T
    test_X = X[test_ind].T

    train_Y = Y[train_ind].reshape(1,-1)
    test_Y = Y[test_ind].reshape(1,-1)

    print(f"train_X : {train_X.shape}")
    print(f"train_Y : {train_Y.shape}")
    print(f"test_X : {test_X.shape}")
    print(f"test_Y : {test_Y.shape}")

    return train_X,train_Y,test_X,test_Y



def predict(X,params):
    m = X.shape[1]

    Y_pred = np.zeros((1,m))
    cache = forward_propogation(X,params)
    Al = cache["A" + str(len(params)//2)]

    for i in range(Al.shape[1]):
        
        if Al[0,i] > 0.5:
            Y_pred[0,i] = 1
        else:
            Y_pred[0,i] = 0
    
    return Y_pred

def check_accuracy(params,x_train,y_train,x_test,y_test):
    pred_train = predict(x_train,params)
    pred_test = predict(x_test,params)
    
    acc_train = 100-np.mean(np.abs(y_train-pred_train))*100
    acc_test = 100-np.mean(np.abs(y_test-pred_test))*100


    print("Print train accuracy: ",acc_train)
    print("Print test accuracy: ",acc_test)







# L2 regularization ------------------------------------------------------------------------------------------------------------------

def cost_l2(Y_pred,Y,lambd,params):

    m = Y.shape[1]
    epsilon = 1e-15
    Y_pred = np.clip(Y_pred,epsilon,1-epsilon)

    logprob = np.multiply(Y,np.log(Y_pred)) + np.multiply(1-Y,np.log(1-Y_pred)) 
    # calcultate the l2_effect 
    l2_effect = 0
    for i in range(1,len(params)//2 + 1):
        l2_effect += np.sum(np.power(params["W" + str(i)],2))
    
    cost = -(1/m) * np.sum(logprob) + (lambd/(2*m))*l2_effect

    return float(np.squeeze(cost))




def backward_propagation_l2(X,Y,cache,params,lambd):

    """ Backward Propagation 

    X - input feature vector
    Y - labels
    cache - contain forward propagation resutl A0,Z1,A1,Z1 ----Zl,Al
    params - initialize parameter vector that contain W1,b1 to Wl,bl


    what we did here ?
        we calculate the gradient dZ1,dW1,db1 --- dZl,dWl,dbl that use to update parameters 

    """

    # the number of examples in the train dataset
    m = X.shape[1]  
    # number of layers
    l = (len(params)//2) + 1

    # grad to store the gradients 
    grads = {}

    # gradient calcuation for the last value because it uses the sigmoid activation
    grads["dZ" + str(l-1)] = cache["A" + str(l-1)] - Y
    grads["dW" + str(l-1)] = (1/m) * np.dot(grads["dZ"+str(l-1)],cache["A"+str(l-2)].T)
    # the regularization effect 
    grads["dW" + str(l-1)] += (lambd/m) * params["W"+str(l-1)]

    grads["db" + str(l-1)] = (1/m) * np.sum(grads["dZ" + str(l-1)],axis=1,keepdims=True)

    # gradient calculation for rest uses the tanh activation
    for i in range(l-2,0,-1):
        grads["dZ" + str(i)] = np.dot(params["W"+str(i+1)].T,grads["dZ"+str(i+1)]) * (1 - np.power(cache["A" + str(i)],2))
        grads["dW" + str(i)] = (1/m) * np.dot(grads["dZ"+str(i)],cache["A"+str(i-1)].T)
         # the regularization effect 
        grads["dW" + str(i)] += (lambd/m) * params["W"+str(i)]
        grads["db" + str(i)] = (1/m) * np.sum(grads["dZ" + str(i)],axis=1,keepdims=True)

    return grads




def update_parameters_l2(Y,params,grads,learning_rate=0.01,lambd=10):
    """ Update Parameters

    params - initialize parameter vector that contain W1,b1 to Wl,bl
    grads - contain the dZ1,dW1,db1 --- dZl,dWl,dbl
    learnig_rate value of alpha determine teh size of step in the gradien descent 


    """

    # number of layers
    l = len(params) // 2
    m = Y.shape[1]
    l2_factor = 1 - (learning_rate*lambd)/m
    # paremeter updation 
    for i in range(1,l+1):
        params["W" + str(i)] = (params["W" + str(i)] * l2_factor) -  learning_rate * grads["dW" + str(i)]
        params["b" + str(i)] = (params["b" + str(i)] * l2_factor) - learning_rate * grads["db" + str(i)]

    return params



def model_l2(X,Y,layer_dims,history,iteration=1000,learning_rate=0.01,log=True,log_density=100,lambd=10):

    """ Model 

    combine all the steps to get a model that run the learning 
    """

    # initialize the parameters 
    params = initialize_parameter(layer_dims)

    # store the history 
    cost_log = []

    # iterate over 
    for i in range(0,iteration):

        cache = forward_propogation(X,params)
        grads = backward_propagation_l2(X,Y,cache,params,lambd)
        params = update_parameters_l2(Y,params,grads,learning_rate,lambd)    

        # find the predction from the cache contain in the last layer Al
        Y_pred = cache["A" + str(len(layer_dims)-1)]

        # calculate the cost
        c = cost_l2(Y_pred,Y,lambd,params)
        # append the cost to cost_log
        cost_log.append(c)
        # print the cost based on the learning 
        if i%log_density == 0 :
            print(f"cost after {i} iteration: {c}")

    # if loggin is enable store it 
    if log == True:
        history[("L2",learning_rate,iteration,lambd)] = cost_log

    return params




# Dropout Regularization -----------------------------------------------------------------------------------------

def forward_propogation_dropout(X,params,keep_prob):

    """ Forward Prapogation with drop out 
    
    X - input feature vector
    params - initialize parameter vector that contain W1,b1 to Wl,bl
    keep_prob - contain the probability for each layer 

    Here , We calculate ?
        - Z1 to Zl  
        - A1 to Al

        after that 
        - define the Dl same size as al 
        - intialize its value with random between 0 and 1 
        - make all values to 0 and 1 using Dl < keep_prob[l]
        - multiply the Dl to Al and reassign to Al
        - at alst divide the Al / keep_prob

        store all values in the cache 

    """

    # define empty cache dictionary 
    cache = {}
    # calculate the layer using params 
    l = (len(params) // 2) + 1

    # set A0 as it is equal to X input feature 
    cache["A0"] = X 

    # iterate l-1(exclusive) time because ithese are hidden layer that use tanh activation 
    for i in range(1,l-1):
        cache["Z" + str(i)]  = np.dot(params["W" + str(i)],cache["A" + str(i-1)]) + params["b" + str(i)]
        cache["A" + str(i)] = activation(cache["Z" + str(i)],act="tanh")
        # apply the dropuout 
        cache["D" + str(i)] = np.random.rand(*cache["A"+str(i)].shape) < keep_prob[i]
        cache["A" + str(i)]  = np.multiply(cache["A" + str(i)],cache["D" + str(i)]) / keep_prob[i]



    # apply the sigmoid to the last layer and find Wl , bl
    cache["Z" + str(l-1)]  = np.dot(params["W" + str(l-1)],cache["A" + str(l-2)]) + params["b" + str(l-1)]
    cache["A" + str(l-1)] = activation(cache["Z" + str(l-1)],act="sigmoid")

    return cache



def backward_propagation_dropout(X,Y,cache,params,keep_prob):

    """ Backward Propagation 

    X - input feature vector
    Y - labels
    cache - contain forward propagation resutl A0,Z1,A1,Z1 ----Zl,Al
    params - initialize parameter vector that contain W1,b1 to Wl,bl
    keep_prob - containt the keep probability value for each of layer 


    what we did here ?
       -  we calculate the gradient dZ1,dW1,db1 --- dZl,dWl,dbl that use to update parameters 
        - after that we need to applu dropout to each dWl till 1 to l-1 using the Dl vector form the cache 

    """

    # the number of examples in the train dataset
    m = X.shape[1]  
    # number of layers
    l = (len(params)//2) + 1

    # grad to store the gradients 
    grads = {}

    # gradient calcuation for the last value because it uses the sigmoid activation
    grads["dZ" + str(l-1)] = cache["A" + str(l-1)] - Y
    grads["dW" + str(l-1)] = (1/m) * np.dot(grads["dZ"+str(l-1)],cache["A"+str(l-2)].T)
    grads["db" + str(l-1)] = (1/m) * np.sum(grads["dZ" + str(l-1)],axis=1,keepdims=True)

    # gradient calculation for rest uses the tanh activation
    for i in range(l-2,0,-1):
        dA = np.dot(params["W"+str(i+1)].T,grads["dZ"+str(i+1)])
        # apply dropout 
        dA = np.multiply(dA,cache["D"+ str(i)]) / keep_prob[i]
        grads["dZ" + str(i)] = dA * (1 - np.power(cache["A" + str(i)],2))
        grads["dW" + str(i)] = (1/m) * np.dot(grads["dZ"+str(i)],cache["A"+str(i-1)].T)
        grads["db" + str(i)] = (1/m) * np.sum(grads["dZ" + str(i)],axis=1,keepdims=True)

    return grads



def model_dropout(X,Y,layer_dims,keep_prob,history,iteration=1000,learning_rate=0.01,log=True,log_density=100):

    """ Model 

    combine all the steps to get a model that run the learning 
    """

    # initialize the parameters 
    params = initialize_parameter(layer_dims)

    # store the history 
    cost_log = []

    # iterate over 
    for i in range(0,iteration):

        cache = forward_propogation_dropout(X,params,keep_prob)
        grads = backward_propagation_dropout(X,Y,cache,params,keep_prob)
        params = update_parameters(params,grads,learning_rate)    

        # find the predction from the cache contain in the last layer Al
        Y_pred = cache["A" + str(len(layer_dims)-1)]

        # calculate the cost
        c = cost(Y_pred,Y)
        # append the cost to cost_log
        cost_log.append(c)
        # print the cost based on the learning 
        if i%log_density == 0 :
            print(f"cost after {i} iteration: {c}")

    # if loggin is enable store it 
    if log == True:
        history[("DROPOUT",learning_rate,iteration)] = cost_log

    return params


# Gradient Checking ----------------------------------------------------Functions-----------------------


def vector_to_dictionary(parameters,param_vector,layer_dims):
    """This function is convert the 1d vector back to update the parameter 
        
    """

    l = len(layer_dims)

    ind = 0
    last_ind = 0
    for i in range(1,l):

        last_ind += layer_dims[i] * layer_dims[i-1]
        values = param_vector[ind:last_ind]
        values = values.reshape(layer_dims[i],layer_dims[i-1])
        parameters["W"+str(i)] = values

        ind = last_ind 
        last_ind += layer_dims[i]
        b_values = param_vector[ind:last_ind].reshape(layer_dims[i],1)
        parameters["b" + str(i)] = b_values
        ind = last_ind

    return parameters




def gradient_check(
    X,Y,gradient,parameters,layer_dims,
    forward_fn,cost_fn,
    epsilon=1e-7,
    forward_kwargs=None,
    cost_kwargs=None,
    pass_cost_param=False
):
    """
    This function is more general implementation 
    arguments : 
        - X,Y training dataset 
        - gradient (calculated from the backpropagation )
        - forward_fn (forward propagation function )
        - cost_fn (cost calculatin function )
        - forward_kwargs ( extra argument value for forward_fn)
        - cost_kwargs (extra cost_fn argument values )

      Gradient check : it is method to check the implementation of the backpropagation is working correctly or not .
        - convert the parameter dictionary to 1D vector 
        - create the vector to store the J(theta + epsilon) , J(theta - epsilon) and approx gradient
        - store the values of the parameter in grad 1D vector from the backpropogation . (This is the actual gradient)

        - iteratre over the vector parameter 
            - calculate the grad_approx[i] for each parameter

        - find our the eclidean distance between the grad and gradapprox 
            - if distace is greater than the range (10^-7 && 10^-8) than there is error in the implementation 
    """

    forward_kwargs = forward_kwargs or {}
    cost_kwargs = cost_kwargs or {}

    # convert the parameters dictionary into 1D vector 
    parameters_vec = np.concatenate([v.ravel() for v in parameters.values()])
    parameter_num = len(parameters_vec)

    J_plus = np.zeros((parameter_num,1))
    J_minus = np.zeros((parameter_num,1))
    gradapprox = np.zeros((parameter_num,1))

    for i in range(0,parameter_num):

        theta_plus = np.copy(parameters_vec)
        theta_plus[i] += epsilon
        plus_params = vector_to_dictionary(parameters,theta_plus,layer_dims)
        cache = forward_fn(X,plus_params,**forward_kwargs)
        if pass_cost_param:
            J_plus[i] = cost_fn(cache["A"+str(len(plus_params)//2)],Y,params=plus_params,**cost_kwargs)
        else:
            J_plus[i] = cost_fn(cache["A"+str(len(plus_params)//2)],Y,**cost_kwargs)


        theta_minus = np.copy(parameters_vec)
        theta_minus[i] -= epsilon
        minus_params = vector_to_dictionary(parameters,theta_minus,layer_dims)
        cache = forward_fn(X,minus_params,**forward_kwargs)
        if pass_cost_param:
            J_minus[i] = cost_fn(cache["A"+str(len(minus_params)//2)],Y,params=minus_params,**cost_kwargs)
        else:
            J_minus[i] = cost_fn(cache["A"+str(len(minus_params)//2)],Y,**cost_kwargs)

        gradapprox[i] = (J_plus[i] - J_minus[i]) / (2*epsilon)

    L = len(layer_dims) - 1
    grad = np.concatenate([gradient[k].ravel() for i in range(1, L + 1) for k in (f"dW{i}", f"db{i}")]).reshape(-1, 1)

    numerator = np.linalg.norm(grad - gradapprox)
    denominator = np.linalg.norm(grad) + np.linalg.norm(gradapprox)

    difference = numerator / denominator

    if difference > 2e-7:
        print(f"Backpropagation have some error !! : Euclidean distance {difference}")
    else:
        print(f"Backpropagation working correctly :) Euclidean distance {difference}")

 

def model_mini_batch(X,Y,layer_dims,log_history,epochs=1000,learning_rate=0.01,mini_batch_size=64,seed=0,log=True):

    # initialize the parameters 
    params = initialize_parameter(layer_dims)

    costs = []
    # iterate over 
    for i in range(0,epochs):

        seed += 1
        mini_batches = random_mini_batches(X, Y, mini_batch_size, seed)

        epoch_cost = 0
        for mini_batch in mini_batches:
            
            (mini_x,mini_y) = mini_batch
            cache = forward_propogation(mini_x,params)

            y_pred = cache["A" + str(len(layer_dims) - 1)]
            epoch_cost += cost(y_pred, mini_y) * mini_x.shape[1] / X.shape[1]

            grads = backward_propagation(mini_x,mini_y,cache,params)
            params = update_parameters(params,grads,learning_rate)    


        costs.append(epoch_cost)
        if log and i%1000 == 0:
            print(f"cost after {i+1} epoches: {c}")

    log_history[("MINI_BATCH",learning_rate,epochs)] = costs

    return params



def model(X,Y,logs,epochs,layer_dims,keep_prob,learning_rate=0.01,lambd=0.1,optimization="none",livelog=False,log_density=1000,mini_batch_size=64,seed=0):

    param = []
    if optimization == "none":
        param = model_n(X,Y,layer_dims,history=logs,iteration=epochs,learning_rate=learning_rate,log=livelog,log_density=log_density)
    elif optimization == "L2":
        param = model_l2(X,Y,layer_dims,logs,epochs,learning_rate,livelog,log_density,lambd)
    elif optimization == "dropout":
        param = model_dropout(X,Y,layer_dims,keep_prob,logs,epochs,learning_rate,livelog,log_density)
    elif optimization == "mini_batch":
        param = model_mini_batch(X,Y,layer_dims,logs,epochs,learning_rate,mini_batch_size,seed,livelog)

    return param