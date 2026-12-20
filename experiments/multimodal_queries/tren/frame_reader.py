"""5-fps sampling and source offsets, as used in the evaluated prototype."""
def original_frames(row, wanted):
    """Read original RGB frames at existing 5-fps benchmark indices, with offsets."""
    import av
    wanted = sorted(set(map(int, wanted)))
    if not wanted:
        return
    with av.open(row['video_path']) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        tb = float(stream.time_base)
        offset = row['source_offset']
        index = 0
        def seek(frame):
            container.seek(int(max(0, offset + frame / 5 - 1) / tb), stream=stream, backward=True)
        seek(wanted[0])
        while index < len(wanted):
            reseek = False
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                t = frame.pts * tb
                while index < len(wanted) and offset + wanted[index] / 5 <= t + .5 / 30:
                    yield wanted[index], frame.to_ndarray(format='rgb24')
                    index += 1
                if index >= len(wanted):
                    return
                if offset + wanted[index] / 5 - t > 10:
                    seek(wanted[index]); reseek = True; break
            if not reseek:
                raise ValueError('Requested frame was not decoded')
