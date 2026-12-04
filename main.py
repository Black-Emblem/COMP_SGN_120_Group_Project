import vehicle_sound_feature_extraction

def main(load_images: bool, create_images: bool, play_samples: bool):

    dir=r"D:\a.b.c - Copy"

    df, label_maps = vehicle_sound_feature_extraction.load_wav_files(dir)
    vehicle_sound_feature_extraction.analyse_classes_and_sample_count(df, label_maps)

    df = vehicle_sound_feature_extraction.compute_cqt_batch(df)
    df = vehicle_sound_feature_extraction.mfcc_batch(df)
    df = vehicle_sound_feature_extraction.stft_mag_batch(df)
    df = vehicle_sound_feature_extraction.log_mel_batch(df)
    df = vehicle_sound_feature_extraction.zrc_batch(df)

    if play_samples:
        vehicle_sound_feature_extraction.play_samples_by_class(df)

    if create_images:
        df = vehicle_sound_feature_extraction.create_classification_images(df, label_maps, compute_img = True, pass_updated_df = True, save_img = True, save_location = dir, cmap_type = "gray")

    if load_images:
        df = vehicle_sound_feature_extraction.load_classification_images(df, dir, image_type = "all")


    waveforms = df["waveform"].to_numpy()

    #for _, row in df.iterrows():
    #    vehicle_sound_feature_extraction.plot_cqt_spectrogram(
    #        row["cqt"],
    #        sr = 48000,
    #        title = f"CQT ({row['subclass_name']})",
    #    )
    #    vehicle_sound_feature_extraction.plot_mfcc(row)



if __name__ == "__main__":
    main(load_images = True,  create_images = True, play_samples = False)