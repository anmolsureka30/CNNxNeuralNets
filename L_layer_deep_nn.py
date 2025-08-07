######## Import packages , define dataset and activation functions 
import time
import random
import numpy as np
import matplotlib.pyplot as plt
#import tensorflow.keras.datasets as mnist
#import keras.utils as to_cateogorical



x_train = np.loadtxt('dataset_cat/cat_train_x.csv' , delimiter = ',')/255.0
y_train = np.loadtxt('dataset_cat/cat_train_y.csv',delimiter=',').reshape(1,x_train.shape[1])
x_test = np.loadtxt('dataset_cat/cat_test_x.csv', delimiter = ',')/255.0
y_test = np.loadtxt('dataset_cat/cat_test_y.csv', delimiter=',').reshape(1,x_test.shape[1])

index = random.randrange(0, x_train.shape[1])
plt.imshow(x_train[:, index].reshape(64,64, 3))
plt.show()

def sigmoid(Z):
    A = 1/(1+np.exp(-Z))
    return A

def softmax(z):
    expZ = np.exp(z)
    return expZ/(np.sum(expZ, 0))

def relu(Z):
    A = np.maximum(0,Z)
    return A

def tanh(x):
    return np.tanh(x)

def derivative_relu(Z):
    return np.array(Z > 0, dtype = 'float')

def derivative_tanh(x):
    return (1 - np.power(x, 2))



######## INITIALIZE PARAMETERS #########
#### initialize W with random & B with zeros
# layer_dims is list : contain no of neurons in each layer
# paramters is a dict : initialize the weights and biases for l layers.

def initialize_parameters(layer_dims):
    parameters={}
    L = len(layer_dims)
    for l in range(1,L):
        parameters['W' + str(l)]= np.random.randn(layer_dims[l], layer_dims[l-1])/np.sqrt(layer_dims[l-1])
        ## /np.sqrt() done to prevent vanishing gradient problem due to high weights
        parameters['B' + str(l)]=np.zeros((layer_dims[l],1))
    return parameters






######## Forward Propogation
def forward_propagation(x , parameters , activation):
    forward_cache={}
    forward_cache['A0']=x
    L = len(parameters)//2
    for l in range(1,L):
        forward_cache['Z' + str(l)]=parameters['W' + str(l)].dot(forward_cache['A' + str(l-1)]) + parameters['B'+str(l)]
        if activation == 'relu':
            forward_cache['A' + str(l)]= relu(forward_cache['Z'+str(l)])
        if activation == 'tanh':
            forward_cache['A' + str(l)]= tanh(forward_cache['Z'+str(l)])
    forward_cache['Z' + str(L)] = parameters['W' + str(L)].dot(forward_cache['A' + str(L-1)]) + parameters['B' + str(L)]
    if forward_cache['Z'+str(L)].shape[0]==1:
        forward_cache['A' + str(L)]= sigmoid(forward_cache['Z'+str(L)])
    else:
        forward_cache['A' + str(L)]= softmax(forward_cache['Z'+str(L)])
    return forward_cache['A'+str(L)], forward_cache


    
        
######## COMPUTING COST 
###### We have different cost fxns fir binary and multiclass classifciation
def compute_cost(AL, Y):
    m = Y.shape[1]
    
    if Y.shape[0] == 1:
        cost = (1./m) * (-np.dot(Y,np.log(AL).T) - np.dot(1-Y, np.log(1-AL).T))
    else:
        cost = -(1./m) * np.sum(Y * np.log(AL))
        
    cost = np.squeeze(cost)      # To make sure your cost's shape is what we expect (e.g. this turns [[17]] into 17).
    
    return cost
    
####### Backward Propogation 

def backward_propagation( AL , Y , parameters , forward_cache , activation):
    grads={}
    L = len(parameters)//2
    m = AL.shape[1]
    grads['dZ'+str(L)]= AL - Y
    grads['dW'+str(L)]=1./m*np.dot(grads['dZ' + str(L)] , forward_cache['A' + str(L-1)].T)
    grads['dB'+ str(L)]= 1./m*np.sum(grads['dZ'+str(L)],axis=1 , keepdims=True)
    for l in reversed(range(1,L)):
        if activation== 'tanh':
            grads['dZ'+str(l)]= np.dot(parameters['W'+str(l+1)].T,grads['dZ'+str(l+1)])*derivative_tanh(forward_cache['Z'+str(l)])
        else:
            grads['dZ'+str(l)]= np.dot(parameters['W'+str(l+1)].T,grads['dZ'+str(l+1)])*derivative_relu(forward_cache['Z'+str(l)])
        grads['dW'+str(l)]=1./m*np.dot(grads['dZ' + str(l)] , forward_cache['A' + str(l-1)].T)
        grads['dB'+ str(l)]= 1./m*np.sum(grads['dZ'+str(l)],axis=1 , keepdims=True)
        
    return grads 


#### update parameters after each forward & backward propagation cycle

def upgrade_parameters(parameters , grads , learning_rate):
    L = len(parameters) // 2 
    
    for l in range(L):
        parameters["W" + str(l+1)] = parameters["W" + str(l+1)] - learning_rate * grads["dW" + str(l+1)]
        parameters["B" + str(l+1)] = parameters["B" + str(l+1)] - learning_rate * grads["dB" + str(l+1)]
        
    return parameters

########### accuracy and main model:
def predict(X, Y, parameters, activation):

    m = X.shape[1]
    y_pred, caches = forward_propagation(X, parameters, activation)
    
    if Y.shape[0] == 1:
        y_pred = np.array(y_pred > 0.5, dtype = 'float')
    else:
        Y = np.argmax(Y, 0)
        y_pred = np.argmax(y_pred, 0)
    
    return np.round(np.sum((y_pred == Y)/m), 2)

def model(X, Y, layer_dims, learning_rate = 0.03, activation = 'relu', num_iterations = 3000):#lr was 0.009

    np.random.seed(1)
    costs = []              
    
    parameters = initialize_parameters(layer_dims)

    for i in range(0, num_iterations):

        AL, forward_cache = forward_propagation(X, parameters, activation)

        cost = compute_cost(AL, Y)

        grads = backward_propagation(AL, Y, parameters, forward_cache, activation)

        parameters = upgrade_parameters(parameters, grads, learning_rate)
        
        if i % (num_iterations/10) == 0:
            print("\niter:{} \t cost: {} \t train_acc:{} \t test_acc:{}".format(i, np.round(cost, 2), predict(x_train, y_train, parameters, activation), predict(x_test, y_test, parameters, activation)))
        
        if i % 10 == 0:
            print("==", end = '')

       
    return parameters  

layer_dims = [x_train.shape[0], 20, 7, 5, y_train.shape[0]] #  4-layer model
lr = 0.0075
iters = 2500

parameters = model(x_train, y_train, layer_dims, learning_rate = lr, activation = 'relu', num_iterations = iters)


