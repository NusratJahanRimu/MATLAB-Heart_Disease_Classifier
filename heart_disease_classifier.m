

clear; clc; close all;

%% 1. Data Generation (Features and Labels)
% Features: [Age, MaxHeartRate, Cholesterol]
features = [
    45, 150, 220; % Healthy
    60, 110, 300; % Disease
    35, 170, 190; % Healthy
    55, 120, 280; % Disease
    40, 160, 210; % Healthy
    65, 105, 310; % Disease
    30, 180, 180; % Healthy
    58, 115, 295  % Disease
    ];

% Labels: 1 = Heart Disease, 0 = Healthy
labels = [0; 1; 0; 1; 0; 1; 0; 1];

%% 2. Train the Machine Learning Model (Optimized for Visualization)
% We use 'fitctree' to create a Decision Tree.
% 'MinParentSize', 2 is added to force the tree to branch even with small data.
model = fitctree(features, labels, ...
    'PredictorNames', {'Age', 'MaxHeartRate', 'Cholesterol'}, ...
    'MinParentSize', 2, ...
    'MinLeafSize', 1);

%% 3. Test the model with a new person's data
% New Person: Age 58, Max Heart Rate 115, Cholesterol 290
new_person = [58, 115, 290];
prediction = predict(model, new_person);

%% 4. Display Results in the Command Window
fprintf('--- Heart Disease Prediction Result ---\n');
fprintf('Testing Data: Age=%d, MaxHR=%d, Cholesterol=%d\n', new_person);
if prediction == 1
    fprintf('Prediction: [1] High Risk of Heart Disease\n');
else
    fprintf('Prediction: [0] Low Risk / Healthy\n');
end
fprintf('---------------------------------------\n');

%% 5. Visualize the Decision Tree
% This will open the Classification Tree Viewer with visible branches.
view(model, 'Mode', 'graph');