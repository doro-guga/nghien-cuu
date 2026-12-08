% The model function takes as inputs the model parameters parameters, the feature matrix X,
% the adjacency matrix A, the number of nodes per graph numNodes, and the number of heads numHeads, 
% and returns the predictions and the attention scores.

function [Y,attentionScores] = model(parameters,X,A,numNodes,numHeads)

weights = parameters.attn1.weights;
numHeadsAttention1 = numHeads.attn1;

Z1 = X;
[Z2,attentionScores.attn1] = graphAttention(Z1,A,weights,numHeadsAttention1,"cat");
Z2  = elu(Z2);

weights = parameters.attn2.weights;
numHeadsAttention2 = numHeads.attn2;

[Z3,attentionScores.attn2] = graphAttention(Z2,A,weights,numHeadsAttention2,"cat");
Z3  = elu(Z3) + Z2;
%Z3 = elu(Z3);

weights = parameters.attn3.weights;
numHeadsAttention3 = numHeads.attn3;

[Z4,attentionScores.attn3] = graphAttention(Z3,A,weights,numHeadsAttention3,"mean");
Z4 = globalAveragePool(Z4,numNodes);

%Y = sigmoid(Z4);

%Y_binary = zeros(size(Y)); % Initialize binary predictions

%threshold = 0.7; % Set the threshold for binary classification

% Apply thresholding to convert probabilities to binary predictions
%Y_binary(Y >= threshold) = 1; % Predict class 1 for probabilities >= threshold
%Y_binary(Y < threshold) = 0;  % Predict class 0 for probabilities < threshold

%Y = Y_binary;

Y = softmax(Z4, 'DataFormat', 'BC');

end