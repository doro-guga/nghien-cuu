
%%
miniBatchsize = 300;

ad = load('<LOCAL_PATH>');
fe = load('<LOCAL_PATH>');
TT = load('<LOCAL_PATH>');

%%
ad.adjacency = ad.adjacency(:, :, 1:500);
fe.features = fe.features(:, :, 1:500);
TT.TTrain = TT.TValidation(1:500,:);

%%
feD = arrayDatastore(fe.features,IterationDimension=3);
adD = arrayDatastore(ad.adjacency,IterationDimension=3);
dsVal = combine(feD,adD);

%%
dsVal.UnderlyingDatastores{1}.ReadSize = miniBatchsize;
dsVal.UnderlyingDatastores{2}.ReadSize = miniBatchsize;

%%
%Create a structure to contain the number of heads for the attention operations.
numHeads = struct;

%Specify 3 heads for the first and second attention operations. Specify 5 heads for the third attention operation.
numHeads.attn1 = 4;
numHeads.attn2 = 4;
numHeads.attn3 = 5;

%Create a structure to contain the learnable parameters for the model.
parameters = struct;

%% Initialize the weights of the first attention operation to have an output size of 96. The input size is the number of channels of the input feature data.

numInputFeatures = 1;
numHiddenFeatureMaps = 96;
numClasses = 5;

sz = [numInputFeatures numHiddenFeatureMaps];
numOut = numHiddenFeatureMaps;
numIn = numInputFeatures;

parameters.attn1.weights.linearWeights = initializeGlorot(sz,numOut,numIn);
parameters.attn1.weights.attentionWeights = initializeGlorot([numOut 2],1,2*numOut);

sz = [numHiddenFeatureMaps numHiddenFeatureMaps];
numOut = numHiddenFeatureMaps;
numIn = numHiddenFeatureMaps;

parameters.attn2.weights.linearWeights = initializeGlorot(sz,numOut,numIn);
parameters.attn2.weights.attentionWeights = initializeGlorot([numOut 2],1,2*numOut);

numOutputFeatureMaps = numHeads.attn3*numClasses;

sz = [numHiddenFeatureMaps numOutputFeatureMaps];
numOut = numClasses;
numIn = numHiddenFeatureMaps;
parameters.attn3.weights.linearWeights = initializeGlorot(sz,numOut,numIn);
parameters.attn3.weights.attentionWeights = initializeGlorot([numOutputFeatureMaps 2],1,2*numOut);
%%
Y = model(parameters,fe.features,ad.adjacency,)

%%
x = allValidationLosses(1,:,:,:);
%%
% Read all the data from dsVal
allData = readall(dsVal);

% Specify the number of subsets
numSubsets = 7;

reset(dsVal);
x = read(dsVal);
x = x{1};
numSamples = size(x.features,3);

% Calculate the number of samples per subset
samplesPerSubset = ceil(numSamples / numSubsets);
%%

% Divide dsVal into subsets
subds = cell(1, numSubsets);
equiTT = cell(1, numSubsets);
for i = 1:numSubsets
    % Calculate start and end indices for this subset
    startIdx = (i - 1) * samplesPerSubset + 1;
    endIdx = min(i * samplesPerSubset, numSamples);

    F = allData{1};
    A = allData{2};

    % Extract subset data
    subsetF = F.features(:,:,startIdx:endIdx);
    subsetA = A.adjacency(:,:,startIdx:endIdx);
    
    % Create a datastore for this subset

    subfeD = arrayDatastore(subsetF,IterationDimension=3);
    subadD = arrayDatastore(subsetA,IterationDimension=3);
    divds = combine(subfeD,subadD);

    TTsub = TT.TTrain(startIdx:endIdx,:);
    
    % Store the subset datastore
    subds{i} = divds;
    equiTT{i} = TTsub;
end
%%
z = read(subds);
z = z{1};
%%
                    YValidation = modelPredictions(parameters, dsVal, numHeads);
                    %%
                    lossValidation = crossentropy(YValidation, TT.TTrain, ClassificationMode="single-label", DataFormat="BC");
                    lossValidation = double(lossValidation);
%% Test code
adjT = load('<LOCAL_PATH>');
feaT = load('<LOCAL_PATH>');
TT = load('<LOCAL_PATH>');
%disp(size(adjT.adjacency,3))

%% Convert Train
featuresTrain = arrayDatastore(feaT,IterationDimension=3);
adjacencyTrain = arrayDatastore(adjT,IterationDimension=3);
targetTrain = arrayDatastore(TT.TTrain);

dsTrain = combine(featuresTrain,adjacencyTrain);

%%
%Create a structure to contain the number of heads for the attention operations.
numHeads = struct;

%Specify 3 heads for the first and second attention operations. Specify 5 heads for the third attention operation.
numHeads.attn1 = 3;
numHeads.attn2 = 3;
numHeads.attn3 = 5;

%Create a structure to contain the learnable parameters for the model.
parameters = struct;

%% Initialize the weights of the first attention operation to have an output size of 96. The input size is the number of channels of the input feature data.

numInputFeatures = size(feaT.features,2);
numHiddenFeatureMaps = 96;
numClasses = 5;

sz = [numInputFeatures numHiddenFeatureMaps];
numOut = numHiddenFeatureMaps;
numIn = numInputFeatures;

parameters.attn1.weights.linearWeights = initializeGlorot(sz,numOut,numIn);
parameters.attn1.weights.attentionWeights = initializeGlorot([numOut 2],1,2*numOut);

sz = [numHiddenFeatureMaps numHiddenFeatureMaps];
numOut = numHiddenFeatureMaps;
numIn = numHiddenFeatureMaps;

parameters.attn2.weights.linearWeights = initializeGlorot(sz,numOut,numIn);
parameters.attn2.weights.attentionWeights = initializeGlorot([numOut 2],1,2*numOut);

numOutputFeatureMaps = numHeads.attn3*numClasses;

sz = [numHiddenFeatureMaps numOutputFeatureMaps];
numOut = numClasses;
numIn = numHiddenFeatureMaps;
parameters.attn3.weights.linearWeights = initializeGlorot(sz,numOut,numIn);
parameters.attn3.weights.attentionWeights = initializeGlorot([numOutputFeatureMaps 2],1,2*numOut);

%%


%%
target = readtable('<LOCAL_PATH>');
%target.Var1 = [];
classNames = unique(target.label);
%% Initialize the weights of the first attention operation to have an output size of 96. The input size is the number of channels of the input feature data.

numInputFeatures = size(featuredataT.features,2);
numHiddenFeatureMaps = 96;
numClasses = numel(classNames);

sz = [numInputFeatures numHiddenFeatureMaps];
numOut = numHiddenFeatureMaps;
numIn = numInputFeatures;

parameters.attn1.weights.linearWeights = initializeGlorot(sz,numOut,numIn);
parameters.attn1.weights.attentionWeights = initializeGlorot([numOut 2],1,2*numOut);



%% Draw Graph 1( Use for writing in paper)

adjA = load('A_de_ve.mat');
adjA = adjA.adjacency;
numN = load('So_node_tung_graph_cua_A_de_ve.mat');
numN = numN.numNodes;

%% Select and draw for the first build graph

% Given edge list
numNodesFirstGraph = numN(1);

adjacencyFirstGraph = adjA(1:numNodesFirstGraph, 1:numNodesFirstGraph);
A = full(adjacencyFirstGraph);
%adjacencyFirstGraph = adjacencyFirstGraph - speye(size(adjacencyFirstGraph));


G = graph(adjacencyFirstGraph);

% Plot the graph
figure;
plot(G, 'Layout', 'force', 'MarkerSize', 10);

% Add labels to the nodes
nodeLabels = arrayfun(@num2str, 1:13, 'UniformOutput', false);
text(G.XData, G.YData, nodeLabels, 'FontSize', 8, 'FontWeight', 'bold', 'HorizontalAlignment', 'center');

% Add title and axis labels
title('Graph Visualization');
xlabel('X-axis');
ylabel('Y-axis');

%% Test preprocessMiniBatch2
[features, adjacency, numNodes] = preprocessMiniBatch_test(feaT.features, adjT.adjacency);

%%
Y = modelPredictions_test(parameters, dsTrain, numHeads);

%% test loss function
AT = ATrain;
para = parameters;
XT = XTrain;
NNodes = numNodes;
Tt = TTrain;
c = numHeads;

            disp("Size of XTrain:")
            disp(size(XT))
            disp("Size of ATrain:")
            disp(size(AT))
            disp("NumNodes::")
            disp(size(numNodes))
            disp("sumNumNodes::")
            disp(gather(sum(numNodes, 'all')))
            disp("Size of TTrain::")
            disp(size(Tt))
%% v=test loss function
%[loss,gradients,Y] = dlfeval(@modelLoss,parameters,XTrain,ATrain,numNodes,TTrain,numHeads);
Y = model(parameters,XT,AT,NNodes,NHeads);
disp(size(Y))

%% TEST TINH TOAN tranh exceed memory
tmpkey = key;
tmpquery = query;
tmpkey2 = permute(key,[2, 1, 3]);

%% Test return label from probability softmax
% Determine the predicted class label
% Example probabilities output by softmax stored in a dlarray
prob= dlarray([0.09003057, 0.66524096, 0.24472847; 
                          0.1, 0.2, 0.7; 
                          0.3, 0.4, 0.3]);

% Find the maximum probability value and its index for each row
[~, max_indices] = max(prob, [], 2);

% Determine the number of classes
num_cat= size(prob, 2);

% Initialize one-hot encoding matrix
onehot_labels = zeros(size(prob));

% Update one-hot encoding matrix
for i = 1:numel(max_indices)
    onehot_labels(i, max_indices(i)) = 1;
end

% Convert to dlarray
onehot_labels_dlarray = dlarray(onehot_labels, 'BC');

% Display the one-hot encoded labels
disp("One-hot encoded labels:");
disp(onehot_labels_dlarray);

%%
% Example predicted probabilities (softmax output)
YValidation = dlarray([0.2, 0.7, 0.1;   % Sample 1: Probabilities for classes 1, 2, and 3
                        0.6, 0.3, 0.1;   % Sample 2: Probabilities for classes 1, 2, and 3
                        0.1, 0.4, 0.5]); % Sample 3: Probabilities for classes 1, 2, and 3

% Example true labels (one-hot encoded)
TValidation = dlarray([1, 0, 0;   % Sample 1: True label for class 1
                        0, 1, 0;   % Sample 2: True label for class 2
                        0, 0, 1]); % Sample 3: True label for class 3

% Compute the cross-entropy loss
lossValidation = crossentropy(YValidation, TValidation, 'DataFormat', 'BC');

% Display the computed loss
disp(lossValidation);

%%
% Get the training data from the combined datastore using a cell array
% Read all data from the combined datastore into a cell array
allData = readall(dsTrain);

% Initialize a cell array to store the selected data for each column
TData = cell(1, size(allData, 2));

% Select the data for each column using the indices from trainingIdx
for col = 1:size(allData, 2)
    TData{col} = allData(trainingIdx(:, 1), col);
end
%%
% Assuming T is a cell array of size 3200x1, with each cell containing a 41x1 double array

% Convert the cell array to a 3D array
fArray = cell2mat(TData{1}');

% Permute the dimensions to rearrange the array to 41x1x3200
fArray = permute(fArray, [1, 3, 2]);

% Convert the cell array to a 3D array
aArray = cat(3, TData{2}{:});

% Permute the dimensions to rearrange the array to 41x1x3200

% Convert the cell array to a 3200x5 double array
tArray = cell2mat(TData{3});

% Reshape the array to 3200x5
tArray = reshape(tArray, [], 5);


% Define the number of samples
fT = arrayDatastore(fArray,IterationDimension=3);
aT = arrayDatastore(aArray,IterationDimension=3);
tT= arrayDatastore(tArray);

testdscombine = combine(fT,aT,tT);

%%
checkTfold = readall(TrainDataFoldDs);
checkVfold = readall(ValDataFoldDs);
checkVds = readall(dsValidation);

%%
            allData = readall(dsTrain);
            % Initialize a cell array to store the selected data for each column
            ValDataFold = cell(1, size(allData, 2));
            % Select the data for each column using the indices from trainingIdx
            for col = 1:size(allData, 2)
                ValDataFold{col} = allData(validationIdx(:, 1), col);
            end
            %%        
            % Convert the cell array to a 3D array
            FeatureArrayFoldVal = cell2mat(ValDataFold{1}');
            
            % Permute the dimensions to rearrange the array to 41x1x3200
            FeatureArrayFoldVal = permute(FeatureArrayFoldVal, [1, 3, 2]);
            
            [numRowsFVal, numColsFVal, numSamplesFVal] = size(FeatureArrayFoldVal);

            % Initialize the struct
            FeatureArrayFoldValStruct = struct('features', zeros(numRowsFVal, numColsFVal, numSamplesFVal));
            
            % Assign the data to the struct field
            FeatureArrayFoldValStruct.features = FeatureArrayFoldVal;

            % Convert the cell array to a 3D array
            AdjacencyArrayFoldVal = cat(3, ValDataFold{2}{:});

            [numRowsAVal, numColsAVal, numSamplesAVal] = size(AdjacencyArrayFoldVal);

            % Initialize the struct
            AdjacencyArrayFoldValStruct = struct('adjacency', zeros(numRowsAVal, numColsAVal, numSamplesAVal));
            
            % Assign the data to the struct field
            AdjacencyArrayFoldValStruct.adjacency = AdjacencyArrayFoldVal;
                     
            % Convert the cell array to a 3200x5 double array
            TArrayFoldVal = cell2mat(ValDataFold{3});
            TArrayFoldVal = reshape(TArrayFoldVal, [], 5);
            
            % Define the number of samples
            fTFoldVal = arrayDatastore(FeatureArrayFoldValStruct,IterationDimension=3);
            aTFoldVal = arrayDatastore(AdjacencyArrayFoldValStruct,IterationDimension=3);
            
            ValDataFoldDs = combine(fTFoldVal,aTFoldVal);

%%
% Sample data
tmp = rand(10, 10, 5);  % Replace with your actual data

% Extract the data from dimensions 1, 2, and 3
extractedData = tmp(:,:,1:3);
summedData = sum(extractedData, 3); % Cong tong element wise thanh 1 ma tran moi

% Extract dim4 + 5
dim4 = tmp(:,:,4);
dim5 = tmp(:,:,5);

% Combine summed data with dimensions 4 and 5
combinedData = cat(3, summedData, dim4, dim5);
%%
% Reshape the extracted data into 10x10x3
reshapedData = reshape(extractedData, 10, 10, 3);


% importanceScores will be a 10x10 matrix where each element represents the importance score for the corresponding feature (node)


%% Ve
idx = load("Feature_importance_index_based_on_RF_in_des_order.mat");
%%
sortedImportance = load("Feature_importance_score_based_on_RF_in_des_order.mat");

%Plot feature importances
figure;
bar(sortedImportance.sortedImportance);
xlabel('Feature Index');
ylabel('Feature Importance');
title('Random Forest Feature Importances (Sorted)');

% Select: + Top 4 highest > 1.5 (Out standing) the 5th => rest
         %+ Top 9, cao hon han feature 10 tro di
         %+ Top 16, Tu feature 10 dang giam manh thi den feature 16 gan nhu khong giam
         %+ Top 23, Tu feature 17 dang giam manh thi den feature 23 gan nhu khong giam
         %+ Top 29, Tu 24 dang giam manh thi den fea 29 gan nhu khong giam
         %+ Top 38, Tu 30 dang giam manh thi den fea 38 gan nhu khong giam
         %  Top 41, all features
         % Sau khi xac dinh duoc top feature, vi du nhu top 9 cao nhat =>
         % bat dau giam dan cac feature den khi gap nhom co it fea hon +
         % acc thap hon ( nhom 4 ) => tim dc optimal feature cuoi cung

%%

[tmp] = model(initparameters,XTrain,ATrain,numNodes,numHeads);
%%
tmp = dropoutlayer(Z2);