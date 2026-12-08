 %% Preparing inputs
adjacencyFolder = '<LOCAL_PATH>';
featureFolder = '<LOCAL_PATH>';
% Specify the number of graphs
numGraphs = 1902;

target = readtable('<LOCAL_PATH>');
% target.Var1 = [];

%% Create A

% Initialize the 3D adjacency matrix
adjacency = zeros(250, 250, numGraphs);

% Loop through each graph
for i = 1:numGraphs
    % Load adjacency matrix
    adjacencyMatrix = load(fullfile(adjacencyFolder, sprintf('adjacency_matrix_%d.mat', i)));
    
    % Assuming each adjacency matrix is already of size (41, 41)
    tmpAdjacency = adjacencyMatrix.curadjacencyMatrix;
    
    % Store in the 3D matrix
    adjacency(:, :, i) = tmpAdjacency;
end

disp(size(adjacency))

%% Create X
% Initialize the 3D feature matrix
features = zeros(250, 1, numGraphs);

% Loop through each graph
for i = 1:numGraphs
    % Load feature matrix
    featureMatrix = load(fullfile(featureFolder, sprintf('feature_matrix_%d.mat', i)));
    
    % Assuming each feature matrix is already of size (41, 1)
    tmpFeatures = featureMatrix.curfeatureMatrix;
    
    % Store in the 3D matrix
    features(:, :, i) = tmpFeatures;
end
disp(size(features))
%% Save
outputFolder = '<LOCAL_PATH>'; % Specify the output folder
% Save the matrices in the output folder
save(fullfile(outputFolder, 'adjacency_matrix_4.mat'), 'adjacency');
save(fullfile(outputFolder, 'feature_matrix_4.mat'), 'features');
%save(fullfile(outputFolder, 'target_TR.mat'), 'target');
%% Create datastore
%featuresTrain = arrayDatastore(features,IterationDimension=3);
%adjacencyTrain = arrayDatastore(adjacency,IterationDimension=3);
%targetTrain = arrayDatastore(target);

%dstrain = combine(featuresTrain,adjacencyTrain,targetTrain);
%% Create binary matrix
classNames = unique(target.cancer_type); % Replace 'label' with the actual column name

TTrain = zeros(numGraphs, numel(classNames));

for j = 1:numGraphs
    if ~isempty(target.cancer_type(j)) % Corrected line
        [~, idx] = ismember(target.cancer_type(j), classNames);
        TTrain(j, idx) = 1;
    end
end

%outputFolder = '<LOCAL_PATH>';
save(fullfile(outputFolder, 'TTrain_4.mat'), 'TTrain');
