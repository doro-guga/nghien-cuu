%% Load training set X
% Specify the file path
filePath = '<LOCAL_PATH>';

% Read the CSV file into a table
traindata = readtable(filePath);
% traindata.Var1 = [];
%traindata = traindata(:, {'protocol_type', 'service', 'src_bytes', 'wrong_fragment',...
%       'num_failed_logins', 'su_attempted', 'num_root', 'num_access_files',...
%       'count', 'serror_rate', 'srv_serror_rate', 'rerror_rate',...
%       'same_srv_rate', 'diff_srv_rate', 'dst_host_same_srv_rate',...
%       'dst_host_diff_srv_rate', 'dst_host_srv_diff_host_rate',...
%       'dst_host_serror_rate', 'dst_host_rerror_rate'});


%% Demo construction graph for the first row
% Each row is a graph
% Each graph has a label from y_train
% Each graph has 41 nodes, each node has 1 value
% => feature vector has size (41,1)
% A[i;j]: euclidean dis between i;j

firstRow = table2array(traindata(1, :));

% Compute the Euclidean distance between each pair of values
distances = pdist(firstRow', 'euclidean');  % Note the transpose of firstRow

% Convert the condensed distances to a square matrix
adjacencyMatrix = squareform(distances);

% Extract feature vector
featurevector = firstRow';

%% Check number of edges
%nonzero = nnz(adjacencyMatrix);
nonzero = nnz(adjacencyMatrix)/2;

% Get the number of nodes in the current graph
numNodesInGraph = size(adjacencyMatrix, 1);

%% Creating training subgraph

% Create folders to save adjacency matrices and feature matrices
adjacencyFolder = '<LOCAL_PATH>';
featureFolder = '<LOCAL_PATH>';

for i = 1:size(traindata, 1)
    % Extract data for the current graph
    currentGraphData = table2array(traindata(i, 1:242));
    
    % Compute the Euclidean distance between each pair of values
    curdistances = pdist(currentGraphData', 'euclidean');  % Note the transpose of firstRow
    
    % Convert the condensedS distances to a square matrix
    curadjacencyMatrix = squareform(curdistances);
    
    % Extract feature vector
    curfeatureMatrix = currentGraphData';
    
    % Save the adjacency matrix
    save(fullfile(adjacencyFolder, sprintf('adjacency_matrix_%d.mat', i)), 'curadjacencyMatrix');
    
    % Save the feature matrix
    save(fullfile(featureFolder, sprintf('feature_matrix_%d.mat', i)), 'curfeatureMatrix');
end

