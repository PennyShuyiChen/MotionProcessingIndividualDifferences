%% Get the MLE estimates for 43 subjects for ALL 3 tasks
% a) The estimates from the FAST aer used as the initial parameters (params0)
% for MLE estimates.
% b) Current estimates in 'MLE_summer19' do not include baseline (R0) parameter
% c) par 1-21 M; par 22-43 F
% d) Group bootstrapped results - group ploting  
% ******* LAST UPDATE: 05132024 PSC **************************

%% 1) Initializations - estimate bounds 
clear; close all; clc;

Nsub = 43;
baseline = 0;
plotYN =1;
order = [4	5	6	18	21	24	37	42	43	10	12	22	36	2	19	32	34	38	39	40	35	1	3	7	8	9	13	14	15	16	17	20	23	25	26	27	28	29	30	31	33	41	11];
expid = 'contrast';
task = 3;  % motion = 1, Mask = 2, Ang = 3
LB = [0.001 0.1 1 0.001 1]; %original
UB = [1    10 50 0.1 5]; %original
% used in FAST: [0.01 1], [0.5 15], [1 50], [0.001 2], [1 5]
% Order: Rmax Slope_n C50 R0 Weibullslope

switch task % task dependent bounds 
    case 1
        taskN = 'Motion'; axismat = [1 100 10 4000]; % Motion task 
        LB = [0.001 1   1 .0001 .3]; 
        UB = [.1    10 100 .03 6]; 
    case 2
        taskN = 'Mask';  axismat = [1 100 1 1000]; % Mask task
        LB = [0.001 .1   1 .00001 .3]; 
        UB = [.5    6 100 .01 6]; 
    case 3
        taskN = 'Angular';  axismat = [1 1000 0.1 10];% Angle task
        LB = [0.1 .1   1 .00001 .3]; 
        UB = [3  6 100 .5 6]; 
end
%% 2) Set up the data frame
for par = 1:Nsub
    y_data = []; x_data = []; r_data = [];
    for i = 1:5 % 5 blocks
        run = i;
        fname = strcat('p',num2str(par),taskN,'|Contrast|', num2str(run), '.mat');
        load(fname);
        X_interest = sort(Ccontrast);
        x_data = [x_data; emat(:,2)]; % contrast
        y_data = [y_data; emat(:,6)]; % threshold measurement
        r_data = [r_data; emat(:,9)]; % correctness
        data = [x_data y_data r_data];
        DATA{:,:,par} = data;
        FAST{par} = myfast;
    end
    row = (par-1)*400+1;
    row_end = row + 399;
    data_all(row:row_end,1:3)= data(1:400,1:3); 
    % all trials available 1-8400 M; 8401-17200 F
    clear data;
end

%% 3) Compute the estimates - parallel processing 
X_plot = exp(linspace(log(1),log(100),100));
for par = 1:Nsub
    myfast = FAST{order(par)};
    data = DATA{:,:,order(par)};
    resampleflag = 0;
    estimate(par,:) = fastEstimate(myfast,[],resampleflag);
    guessFAST(par,:) = estimate(par,:).marg.mean;
    ypredictFAST(par,:) = func_NakaRushton_inv(guessFAST(par,:),X_plot,baseline);
    params0 = double(cell2mat(estimate(par,:).marg.mean));
    
    % try maximum likelihood fitting
    options = optimset('MaxIter', 1e+5, 'MaxFunEvals', 1e+5);
    [rr fval] = fmincon(@(params) get_likeli_inv(params,data,baseline), params0, [],[],[],[],LB,UB,[],options);
    ypredictLikeli(par,:) = func_NakaRushton_inv(rr,X_plot,baseline);
    ypredictLikeli_points(par,:) = func_NakaRushton_inv(rr,X_interest,baseline);
    if (order(par) == 29) && (task == 1)
        rr(1:5) = nan;
    end
    Result(par,:) = [order(par) rr(1) rr(2) rr(3) 1/rr(1)  rr(5)];
end

%% 4) Bootstrapping 
clear x_data; clear y_data; clear r_data; clear sampled_data;
clear btsrr; clear btsfval; clear ypredictLikeli; clear ypredictLikeli_points;
data_all;
conIdx = 1; thIdx = 2; coridx = 3;
nit = 1000;
npoints = 8800; % 1-8400 M; 8401-17200 F (8800)
parfor it = 1:nit
    
    sampled_data = []; x_data = []; y_data = []; r_data = [];
    
    for tr = 1:npoints
        samplethis = randi(npoints) + 8400;
        x_data = [x_data; data_all(samplethis,conIdx)];
        y_data = [y_data; data_all(samplethis,thIdx)];
        r_data = [r_data; data_all(samplethis,coridx)];
    end 
    sampled_data = [x_data y_data r_data];
    
    % fit sampled_data
    % M ave - motion [0.05428 4.4688 6.5236 0.01 2.453];
    % F ave - motion [0.03281 5.0644 5.2470 0.01 2.190];
    % M ave - mask [0.03921 1.8446 21.3167 0.01 1.402];
    % F ave - mask [0.04717 1.9734 24.4154 0.01 1.326];
    % M ave - angle [1.4373 1.9908 15.4729 0.01 1.309];
    % F ave - angle [1.3731 1.8015 19.7474 0.01 1.174];
    params0 = [1.3731 1.8015 19.7474 0.01 1.174];
    
    % try maximum likelihood fitting 
    options = optimset('MaxIter', 1e+5, 'MaxFunEvals', 1e+5);
    
    [btsrr(it,:) btsfval(it,:)] = fmincon(@(params) get_likeli_inv(params,sampled_data,baseline), params0, [],[],[],[],LB,UB,[],options);
    ypredictLikeli(it,:) = func_NakaRushton_inv(btsrr(it,:),X_plot,baseline);
    ypredictLikeli_points(it,:) = func_NakaRushton_inv(btsrr(it,:),X_interest,baseline);
    
end 

figure(777);
for fig = 1:1000
loglog(X_plot,(ypredictLikeli(fig,:)), 'color', [1 0.9 0.9]); hold on;
end 
loglog(X_plot,nanmean(ypredictLikeli,1), 'color', [1 0.3 0.9],'LineWidth',2); hold on;
%% 5) Bootstrapping plots 
% (a) Motion task 
load('Motion.mat'); subplot(131);
subplot(131);
for fig = 1:nit
loglog(X_plot,(btsMotionLikeliF(fig,:)), 'color', [1 0.9 0.9]); hold on;
loglog(X_plot,(btsMotionLikeliM(fig,:)), 'color', [0.9 0.9 1]); hold on;
end 
loglog(X_plot,nanmean(btsMotionLikeliF,1), 'color', [1 0.3 0.9],'LineWidth',2); hold on;
loglog(X_plot,nanmean(btsMotionLikeliM,1), 'color', [0.3 0.3 1],'LineWidth',2); hold on;
loglog(X_interest,nanmean(btsMotionLikeliF_points,1),'ro','MarkerSize',10,'LineWidth',1.5); hold on;
loglog(X_interest,nanmean(btsMotionLikeliM_points,1),'bo','MarkerSize',10,'LineWidth',1.5); hold on;
title('Motion Task - Group Bootstrapping'); 
xlabel('Contrast'); ylabel('Durartion Threshold/ms');

% (b) Mask task 
load('MaskT.mat');subplot(132);
for fig = 1:nit
loglog(X_plot,(btsMaskLikeliF(fig,:)), 'color', [1 0.9 0.9]); hold on;
loglog(X_plot,(btsMaskLikeliM(fig,:)), 'color', [0.9 0.9 1]); hold on;
end 
loglog(X_plot,nanmean(btsMaskLikeliF,1), 'color', [1 0.3 0.9],'LineWidth',2); hold on;
loglog(X_plot,nanmean(btsMaskLikeliM,1), 'color', [0.3 0.3 1],'LineWidth',2); hold on;
loglog(X_interest,nanmean(btsMaskLikeliF_points,1),'ro','MarkerSize',10,'LineWidth',1.5); hold on;
loglog(X_interest,nanmean(btsMaskLikeliM_points,1),'bo','MarkerSize',10,'LineWidth',1.5); hold on;
title('Mask Task - Group Bootstrapping'); 
xlabel('Contrast'); ylabel('Durartion Threshold/ms');

% (c) Angle task 
load('Angle.mat');subplot(133);
for fig = 1:nit
loglog(X_plot,(btsAngleLikeliF(fig,:)), 'color', [1 0.9 0.9]); hold on;
loglog(X_plot,(btsAngleLikeliM(fig,:)), 'color', [0.9 0.9 1]); hold on;
end 
loglog(X_plot,nanmean(btsAngleLikeliF,1), 'color', [1 0.3 0.9],'LineWidth',2); hold on;
loglog(X_plot,nanmean(btsAngleLikeliM,1), 'color', [0.3 0.3 1],'LineWidth',2); hold on;
loglog(X_interest,nanmean(btsAngleLikeliF_points,1),'ro','MarkerSize',10,'LineWidth',1.5); hold on;
loglog(X_interest,nanmean(btsAngleLikeliM_points,1),'bo','MarkerSize',10,'LineWidth',1.5); hold on;

title('Angle Task - Group Bootstrapping'); 
xlabel('Contrast'); ylabel('Angular Threshold/deg');


%% 6) Individual subject plotting - no bootstrapping 
fig = 1;
for par=1:Nsub*plotYN
    myfast = FAST{order(par)};
    data = DATA{:,:,order(par)};
    x_data = data(:,1);        y_data = data(:,2);        r_data = data(:,3);
    if mod(par,15)==1
        figure(fig);
        set(gcf, 'Units', 'Normalized', 'OuterPosition', [0 0 1 1]);
        fig = fig +1;
    end
    jitter = 0.09; % use 0.09 when jitter is needed
    x1 = x_data(find(r_data==1));
    x1 = 10.^(log10(x1) - jitter*rand(length(x1),1)); % 0.06127
    x2 = x_data(find(r_data==0));
    x2 = 10.^(log10(x2) - jitter*rand(length(x2),1));
    if mod(par,15)==0
        subplot(3,5,15)
    else
        subplot(3,5,mod(par,15));
    end
    %loglog(X_plot,ypredictFAST(par,:), 'b'); hold on;
    loglog(X_plot,ypredictLikeli(par,:), 'm'); hold on;
    loglog(x1,y_data(find(r_data==1)),'go'); hold on;
    loglog(x2,y_data(find(r_data==0)),'ro'); hold on;
    axis(axismat);
    Ps = Result(par,:);
    tt = [0,1,1,1,4,1];
    Title_text = strcat('n' , num2str(order(par)),': ');
    for i=2:4
           if i==2
            Ps(i) = round(1/Ps(i),tt(i));
           else
        Ps(i) =  round(Ps(i),tt(i));
           end     
        Title_text = strcat(Title_text,' .. ',num2str(Ps(i)));
    end
    title(Title_text);
    legend('est.likeli','correct','incorrect');
    hold off;
end
