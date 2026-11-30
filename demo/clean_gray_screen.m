function clean_gray_screen
% Clean gray-screen calcium and rescore against five speed levels.
%
% The cleanup is applied to fluorescence only. Running speed is never
% filtered. It is cut into five shared bands, in cm/s:
%   1 still <2,  2 slow 2-10,  3 medium 10-20,  4 fast 20-35,  5 sprint >=35.
% The 2 cm/s edge is the treadmill-noise threshold from the dissertation.
% Association with the level is Spearman, so the label stays ordinal.
%
% Steps, per neuron, on the gray-screen crop:
%   1. Subtract a degree-2 polynomial (session-long bleaching).
%   2. Clip samples beyond 8 robust MAD (single-frame spikes).
%   3. Zero-phase Butterworth low-pass at 1 Hz, inside the GCaMP6f band.
%
% The map score uses the same 30 highest-variance neurons before and after
% cleaning. A self-check on a synthetic trace runs first and must pass.
%
%   octave --no-gui --no-window-system --eval "addpath('demo'); clean_gray_screen"

pkg load signal;
pkg load statistics;

repo_root = fileparts(fileparts(mfilename('fullpath')));
if isempty(repo_root)
    repo_root = pwd;
end
addpath(repo_root);
if exist('/opt/npy-matlab', 'dir')
    addpath('/opt/npy-matlab');
end
cd(repo_root);

assert_cleanup_keeps_state_band();

data_loading;

half_window = 8;
stride = 4;
n_map = 30;
names = {};
raw_mean = [];
clean_mean = [];
raw_map = [];
clean_map = [];
level_counts = [];
level_map_raw = [];
level_map_clean = [];

for i = 1:numel(activity_data)
    if isempty(activity_data{i})
        continue;
    end
    activity = activity_data{i};
    speed = interp1(running_times{i}, running_speeds{i}, ...
        activity_timestamps{i}, 'linear', 'extrap');
    speed = speed(:);
    level = speed_levels(speed);
    full_counts = zeros(1, 5);
    for k = 1:5
        full_counts(k) = nnz(level == k);
    end
    dt = median(diff(activity_timestamps{i}(:)));
    [cleaned, info] = clean_calcium(activity, dt);
    scored = score_pair(activity, cleaned, level, half_window, stride, n_map);

    names{end + 1, 1} = short_name(paths{i}); %#ok<SAGROW>
    raw_mean(end + 1, 1) = scored.r_mean_raw; %#ok<SAGROW>
    clean_mean(end + 1, 1) = scored.r_mean_clean; %#ok<SAGROW>
    raw_map(end + 1, 1) = scored.r_map_raw; %#ok<SAGROW>
    clean_map(end + 1, 1) = scored.r_map_clean; %#ok<SAGROW>
    level_counts(end + 1, :) = scored.counts; %#ok<SAGROW>
    level_map_raw(end + 1, :) = scored.map_raw; %#ok<SAGROW>
    level_map_clean(end + 1, :) = scored.map_clean; %#ok<SAGROW>

    fprintf(['%s  counts [%s]  clipped=%.4f  ', ...
        'rho(mean,level) %.3f -> %.3f  rho(map,level) %.3f -> %.3f\n'], ...
        names{end}, sprintf('%d ', full_counts), info.clip_fraction, ...
        scored.r_mean_raw, scored.r_mean_clean, ...
        scored.r_map_raw, scored.r_map_clean);
end

out_png = getenv('MOTION_CLEAN_PNG');
if isempty(out_png)
    out_png = '/opt/cursor/artifacts/clean_gray_screen.png';
end
save_figure(out_png, names, raw_map, clean_map, level_map_clean);
fprintf('Figure: %s\n', out_png);
fprintf('CLEAN_GRAY_SCREEN DONE\n');
end

function assert_cleanup_keeps_state_band()
    fs = 7.5;
    T = 3000;
    t = (0:T - 1)' / fs;
    state = sin(2 * pi * 0.1 * t);
    bleach = (t / t(end)) .^ 2;
    impulse = zeros(T, 1);
    impulse(400) = 80;
    noise = 0.2 * sin(2 * pi * 3 * t);
    raw = [state + bleach, state + bleach + impulse + noise];
    [cleaned, info] = clean_calcium(raw, 1 / fs);

    r_keep = corr(cleaned(:, 1), state);
    spike_left = max(abs(cleaned(:, 2)));
    high = sin(2 * pi * 3 * t);
    cleaned_high = clean_calcium(high, 1 / fs);
    high_ratio = std(cleaned_high) / std(high);

    fprintf(['Cleanup self-check: r(state)=%.3f spike_left=%.3f ', ...
        '3Hz ratio=%.3f clipped_frac=%.3f\n'], ...
        r_keep, spike_left, high_ratio, info.clip_fraction);
    if r_keep < 0.95 || spike_left > 8 || high_ratio > 0.25
        error('CLEAN_GRAY_SCREEN self-check failed');
    end
    fprintf('CLEAN_GRAY_SCREEN self-check PASS\n');
end

function [cleaned, info] = clean_calcium(activity, dt)
    % Fluorescence only. dt is the calcium frame interval in seconds.
    [n_time, n_cells] = size(activity);
    cleaned = activity;
    x = (0:n_time - 1)' / max(n_time - 1, 1);
    basis = [x .^ 2, x, ones(n_time, 1)];
    n_clip = 0;
    n_finite = 0;
    for n = 1:n_cells
        col = activity(:, n);
        finite = isfinite(col);
        n_finite = n_finite + nnz(finite);
        if nnz(finite) < 8
            cleaned(:, n) = 0;
            continue;
        end
        if ~all(finite)
            col(~finite) = interp1(find(finite), col(finite), find(~finite), ...
                'linear', 'extrap');
        end
        beta = basis(finite, :) \ activity(finite, n);
        col = col - basis * beta;
        center = median(col);
        scale = 1.4826 * median(abs(col - center));
        if scale < 1e-8
            scale = 1;
        end
        limit = 8 * scale;
        clipped = col > center + limit | col < center - limit;
        n_clip = n_clip + nnz(clipped);
        col(col > center + limit) = center + limit;
        col(col < center - limit) = center - limit;
        cleaned(:, n) = col;
    end

    fs = 1 / dt;
    cutoff = min(1.0, 0.4 * fs);
    [b, a] = butter(2, cutoff / (fs / 2), 'low');
    cleaned = filtfilt(b, a, cleaned);

    info.clip_fraction = n_clip / max(n_finite, 1);
    info.cutoff_hz = cutoff;
end

function level = speed_levels(speed)
    % Five shared bands, in cm/s. Level 1 absorbs treadmill jitter below 2.
    level = ones(size(speed));
    level(speed >= 2) = 2;
    level(speed >= 10) = 3;
    level(speed >= 20) = 4;
    level(speed >= 35) = 5;
end

function scored = score_pair(raw, cleaned, level, half_window, stride, n_map)
    scored.r_mean_raw = spearman(mean(raw, 2), level);
    scored.r_mean_clean = spearman(mean(cleaned, 2), level);
    variance = var(raw, 0, 1);
    [~, order] = sort(variance, 'descend');
    keep = order(1:min(n_map, numel(order)));
    [scored.r_map_raw, scored.map_raw, scored.counts] = map_level_corr( ...
        raw(:, keep), level, half_window, stride);
    [scored.r_map_clean, scored.map_clean, ~] = map_level_corr( ...
        cleaned(:, keep), level, half_window, stride);
end

function [r, by_level, counts] = map_level_corr(activity, level, half_window, stride)
    n_time = size(activity, 1);
    centers = (half_window + 1):stride:(n_time - half_window);
    strength = zeros(numel(centers), 1);
    for i = 1:numel(centers)
        c = centers(i);
        window = activity(c - half_window:c + half_window, :);
        C = corrcoef(window);
        mask = ~eye(size(C));
        strength(i) = mean(abs(C(mask)));
    end
    labels = level(centers);
    r = spearman(strength, labels);
    by_level = nan(1, 5);
    counts = zeros(1, 5);
    for k = 1:5
        hit = labels == k;
        counts(k) = nnz(hit);
        if counts(k) > 0
            by_level(k) = mean(strength(hit));
        end
    end
end

function r = spearman(x, y)
    r = corr(tied_rank(x), tied_rank(y));
end

function rank = tied_rank(x)
    x = x(:);
    [sorted, order] = sort(x);
    rank = zeros(numel(x), 1);
    n = numel(x);
    i = 1;
    while i <= n
        j = i;
        while j < n && sorted(j + 1) == sorted(i)
            j = j + 1;
        end
        rank(order(i:j)) = 0.5 * (i + j);
        i = j + 1;
    end
end

function name = short_name(path)
    parts = strsplit(path, filesep);
    if numel(parts) >= 3
        name = strjoin(parts(end - 2:end - 1), '/');
    else
        name = path;
    end
end

function save_figure(out_png, names, raw_map, clean_map, level_map_clean)
    graphics_toolkit('gnuplot');
    figure('visible', 'off', 'position', [40 40 1100 820]);

    subplot('position', [0.08 0.58 0.88 0.35]);
    n = numel(names);
    bar(1:n, [raw_map, clean_map]);
    set(gca, 'xtick', 1:n, 'xticklabel', names);
    xtickangle(25);
    ylabel('Spearman rho');
    legend({'raw', 'cleaned'}, 'location', 'northwest');
    title('Map strength vs five speed levels');
    grid on;

    subplot('position', [0.08 0.10 0.88 0.35]);
    plot(1:5, level_map_clean', '-o', 'linewidth', 1.2);
    set(gca, 'xtick', 1:5, 'xticklabel', ...
        {'1 still <2', '2 slow 2-10', '3 med 10-20', '4 fast 20-35', '5 sprint >=35'});
    xlim([0.8 5.2]);
    ylabel('Mean |correlation|');
    xlabel('Speed level (cm/s)');
    title('Cleaned map strength at each speed level');
    legend(names, 'location', 'eastoutside');
    grid on;

    out_dir = fileparts(out_png);
    if ~isempty(out_dir) && exist(out_dir, 'dir') ~= 7
        mkdir(out_dir);
    end
    print(out_png, '-dpng', '-r120');
    close all;
end
