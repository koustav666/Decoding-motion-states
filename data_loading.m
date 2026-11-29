% Load gray-screen calcium sessions for the motion-state pipeline.
%
% Notebook root, first hit:
%   getenv('MOTION_NOTEBOOKS')
%   fullfile(pwd, 'data', 'notebooks')   thesis sessions from the SC-neuron zip
%   fullfile(pwd, '..', 'notebooks')     original local layout
%
% The thesis mice (SS038, SS041, SS044, SS045, SS047, SS048, all 2015)
% are in Figshare/UCL article 12162324, "sc neurons 2p.zip"
% (CC BY-NC 4.0). Pupil files in that zip are eye.diameter.npy.
%
% Every subject/date/experiment folder that contains _ss_2pCalcium.dff.npy
% is considered, so a 2015 tree loads when it is the root in use and the
% public 2016-2017 tree loads with no hardcoded session list. A session is
% kept only when the gray-screen interval, calcium timestamps, and running
% speed/timestamps are present. Eye traces may be named
% _ss_eye.diameter.npy / _ss_eye.timestamps.npy (public release) or
% eye.diameter.npy / eye.timestamps.npy (thesis export). Missing eye traces
% or _ss_2pRois.xyz.npy are stored as [] and the session is kept. Activity
% is cropped to the first gray-screen interval and is time x neurons.

notebook_root = getenv('MOTION_NOTEBOOKS');
if isempty(notebook_root)
    if exist(fullfile(pwd, 'data', 'notebooks'), 'dir')
        notebook_root = fullfile(pwd, 'data', 'notebooks');
    else
        notebook_root = fullfile(pwd, '..', 'notebooks');
    end
end
fprintf('Notebook root: %s\n', notebook_root);

paths = {};
if exist(notebook_root, 'dir')
    subjects = dir(notebook_root);
    for s = 1:numel(subjects)
        if ~subjects(s).isdir || subjects(s).name(1) == '.'
            continue;
        end
        subject_dir = fullfile(notebook_root, subjects(s).name);
        dates = dir(subject_dir);
        for d = 1:numel(dates)
            if ~dates(d).isdir || dates(d).name(1) == '.'
                continue;
            end
            date_dir = fullfile(subject_dir, dates(d).name);
            experiments = dir(date_dir);
            for e = 1:numel(experiments)
                if ~experiments(e).isdir || experiments(e).name(1) == '.'
                    continue;
                end
                candidate = fullfile(date_dir, experiments(e).name);
                if isfile(fullfile(candidate, '_ss_2pCalcium.dff.npy'))
                    paths{end + 1, 1} = candidate; %#ok<SAGROW>
                end
            end
        end
    end
end
if ~isempty(paths)
    paths = sort(paths);
end

activity_data = cell(length(paths), 1);
activity_timestamps = cell(length(paths), 1);
running_times = cell(length(paths), 1);
running_speeds = cell(length(paths), 1);
eye = cell(length(paths), 1);
eye_timestamps = cell(length(paths), 1);
nROI_pos = cell(length(paths), 1);
loaded_count = 0;
for i = 1:length(paths)
    session_dir = paths{i};
    dff_file = fullfile(session_dir, '_ss_2pCalcium.dff.npy');
    ts_file = fullfile(session_dir, '_ss_2pCalcium.timestamps.npy');
    interval_file = fullfile(session_dir, '_ss_recordings.grayScreen_intervals.npy');
    running_times_file = fullfile(session_dir, '_ss_running.timestamps.npy');
    running_speeds_file = fullfile(session_dir, '_ss_running.speed.npy');
    eye_file = fullfile(session_dir, '_ss_eye.diameter.npy');
    if ~isfile(eye_file)
        eye_file = fullfile(session_dir, 'eye.diameter.npy');
    end
    eye_timestamps_file = fullfile(session_dir, '_ss_eye.timestamps.npy');
    if ~isfile(eye_timestamps_file)
        eye_timestamps_file = fullfile(session_dir, 'eye.timestamps.npy');
    end
    nROI_pos_file = fullfile(session_dir, '_ss_2pRois.xyz.npy');

    if ~isfile(dff_file) || ~isfile(ts_file) || ~isfile(interval_file) || ...
       ~isfile(running_times_file) || ~isfile(running_speeds_file)
        fprintf('Skipping: %s (missing files)\n', session_dir);
        continue;
    end

    dff = readNPY(dff_file);
    timestamps = readNPY(ts_file);
    intervals = readNPY(interval_file);
    timestamps = timestamps(:);
    if size(dff, 1) ~= numel(timestamps) && size(dff, 2) == numel(timestamps)
        dff = dff.';
    end

    if isempty(intervals) || size(intervals, 2) < 2
        if size(intervals, 1) >= 2 && size(intervals, 2) == 1
            intervals = intervals.';
        else
            fprintf('Skipping: %s (invalid interval)\n', session_dir);
            continue;
        end
    end

    interval = intervals(1, :);
    ind_time = find(timestamps > interval(1) & timestamps < interval(2));
    if isempty(ind_time)
        fprintf('Skipping: %s (no data in interval)\n', session_dir);
        continue;
    end

    running_times{i} = readNPY(running_times_file);
    running_speeds{i} = readNPY(running_speeds_file);
    running_times{i} = running_times{i}(:);
    running_speeds{i} = running_speeds{i}(:);
    activity_data{i} = dff(ind_time, :);
    activity_timestamps{i} = timestamps(ind_time);
    if isfile(eye_file) && isfile(eye_timestamps_file)
        eye{i} = readNPY(eye_file);
        eye_timestamps{i} = readNPY(eye_timestamps_file);
        eye{i} = eye{i}(:);
        eye_timestamps{i} = eye_timestamps{i}(:);
    else
        eye{i} = [];
        eye_timestamps{i} = [];
    end
    if isfile(nROI_pos_file)
        nROI_pos{i} = readNPY(nROI_pos_file);
    else
        nROI_pos{i} = [];
    end
    loaded_count = loaded_count + 1;
    fprintf('Loaded: %s (%d timepoints, %d neurons)\n', session_dir, ...
        numel(ind_time), size(activity_data{i}, 2));
end
fprintf('Loaded %d session(s) from %s\n', loaded_count, notebook_root);
