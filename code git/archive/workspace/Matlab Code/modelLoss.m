function [loss,gradients,Y] = modelLoss(parameters,X,adjacencyTrain,numNodes,T,numHeads)

Y = model(parameters,X,adjacencyTrain,numNodes,numHeads);
%Y = Copy_of_model(parameters,X,adjacencyTrain,numNodes,numHeads);
%weights = [2364/(2*2204),2364/(2*160)];
%weights = weights / sum(weights);
%loss = crossentropy(Y, T, 'Weights', weights,'WeightsFormat','BC', 'ClassificationMode', 'single-label', 'DataFormat', 'BC');
loss = crossentropy(Y,T,ClassificationMode="single-label",DataFormat="BC");
%loss = focalCrossEntropy(Y,T,Gamma=2,Alpha=0.3,ClassificationMode="single-label",DataFormat="BC");
% Increasing the value of Gamma increases the sensitivity of the network to misclassified observations.
% Alpha value scales the loss function linearly and is typically set to 0.25. If you decrease Alpha, increase Gamma.
gradients = dlgradient(loss,parameters);

end