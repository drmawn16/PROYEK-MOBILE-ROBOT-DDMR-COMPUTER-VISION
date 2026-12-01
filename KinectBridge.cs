// KinectBridge.cs - membaca SEMUA 6 slot skeleton & depth dari Kinect SDK 1.8 (dengan diagnostik)
// Compile:
//   & "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /platform:x64 /r:"C:\Program Files\Microsoft SDKs\Kinect\v1.8\Assemblies\Microsoft.Kinect.dll" KinectBridge.cs

using System;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using Microsoft.Kinect;

class KinectBridge
{
    const int Port = 9999;
    const int W = 640, H = 480, NJ = 20, MAX_SKEL = 6;
    static readonly object Gate = new object();
    static NetworkStream Client;

    static DepthImagePixel[] px = new DepthImagePixel[W * H];
    static ushort[] depth = new ushort[W * H];
    static Skeleton[] skels = new Skeleton[MAX_SKEL];

    const int OFF_STATE = 4;
    const int OFF_POS = 4 + MAX_SKEL;
    const int OFF_JOINTS = OFF_POS + MAX_SKEL * 3 * 4;
    const int OFF_DEPTH = OFF_JOINTS + MAX_SKEL * NJ * 3 * 4;
    static byte[] packet = new byte[OFF_DEPTH + W * H * 2];

    static void WriteFloat(int offset, float value)
    {
        byte[] b = BitConverter.GetBytes(value);
        packet[offset] = b[0];
        packet[offset + 1] = b[1];
        packet[offset + 2] = b[2];
        packet[offset + 3] = b[3];
    }

    static void Main()
    {
        try
        {
            Console.WriteLine("Mencari sensor Kinect... Jumlah terdeteksi: " + KinectSensor.KinectSensors.Count);

            KinectSensor sensor = null;
            foreach (KinectSensor s in KinectSensor.KinectSensors)
            {
                Console.WriteLine(" - ID: " + s.DeviceConnectionId + " | Status: " + s.Status);
                if (s.Status == KinectStatus.Connected)
                {
                    sensor = s;
                    break;
                }
            }

            if (sensor == null)
            {
                Console.WriteLine("\nGAGAL: Tidak ada sensor dengan status 'Connected'.");
                Console.WriteLine("Cek kemungkinan penyebab:");
                Console.WriteLine(" 1. Jumlah = 0 -> Driver masih Zadig (libusbK/WinUSB), belum dikembalikan ke Microsoft Kinect.");
                Console.WriteLine(" 2. Status = NotPowered -> Adaptor listrik 12V Kinect belum terpasang.");
                Console.WriteLine(" 3. Status = InsufficientBandwidth -> Pindahkan kabel USB ke port USB 2.0.");
                Console.WriteLine("\nTekan ENTER untuk keluar...");
                Console.ReadLine();
                return;
            }

            packet[0] = (byte)'K';
            packet[1] = (byte)'B';
            packet[2] = (byte)'0';
            packet[3] = (byte)'2';

            sensor.DepthStream.Enable(DepthImageFormat.Resolution640x480Fps30);
            sensor.SkeletonStream.Enable();
            sensor.AllFramesReady += OnAllFramesReady;
            sensor.Start();

            TcpListener server = new TcpListener(IPAddress.Loopback, Port);
            server.Start();
            Console.WriteLine("SUKSES: KinectBridge (6-slot) berjalan di 127.0.0.1:" + Port);

            Thread acceptThread = new Thread(delegate()
            {
                while (true)
                {
                    try
                    {
                        TcpClient tcp = server.AcceptTcpClient();
                        tcp.NoDelay = true;
                        lock (Gate)
                        {
                            if (Client != null) { try { Client.Close(); } catch { } }
                            Client = tcp.GetStream();
                        }
                        Console.WriteLine("Python terhubung.");
                    }
                    catch { break; }
                }
            });
            acceptThread.IsBackground = true;
            acceptThread.Start();

            Console.WriteLine("Biarkan jendela ini terbuka. Tekan ENTER untuk berhenti.");
            Console.ReadLine();
            sensor.Stop();
            server.Stop();
        }
        catch (Exception ex)
        {
            Console.WriteLine("\nERROR EKSEKUSI: " + ex.Message);
            Console.WriteLine("Pastikan Kinect Studio / SDK Browser sudah ditutup & tidak ada KinectBridge lain yang berjalan.");
            Console.WriteLine("\nTekan ENTER untuk keluar...");
            Console.ReadLine();
        }
    }

    static void OnAllFramesReady(object sender, AllFramesReadyEventArgs e)
    {
        using (DepthImageFrame df = e.OpenDepthImageFrame())
        using (SkeletonFrame sf = e.OpenSkeletonFrame())
        {
            if (df == null || sf == null) return;

            df.CopyDepthImagePixelDataTo(px);
            sf.CopySkeletonDataTo(skels);

            for (int i = 0; i < px.Length; i++)
            {
                short d = px[i].Depth;
                depth[i] = d > 0 ? (ushort)d : (ushort)0;
            }

            for (int s = 0; s < MAX_SKEL; s++)
            {
                Skeleton sk = skels[s];
                byte st = 0;
                if (sk.TrackingState == SkeletonTrackingState.PositionOnly) st = 1;
                else if (sk.TrackingState == SkeletonTrackingState.Tracked) st = 2;

                packet[OFF_STATE + s] = st;

                int pOff = OFF_POS + s * 12;
                if (st > 0)
                {
                    WriteFloat(pOff, sk.Position.X);
                    WriteFloat(pOff + 4, sk.Position.Y);
                    WriteFloat(pOff + 8, sk.Position.Z);
                }
                else
                {
                    WriteFloat(pOff, float.NaN);
                    WriteFloat(pOff + 4, float.NaN);
                    WriteFloat(pOff + 8, float.NaN);
                }

                int jBase = OFF_JOINTS + s * NJ * 12;
                for (int j = 0; j < NJ; j++)
                {
                    int jOff = jBase + j * 12;
                    Joint jt = sk.Joints[(JointType)j];
                    if (st == 2 && jt.TrackingState != JointTrackingState.NotTracked)
                    {
                        WriteFloat(jOff, jt.Position.X);
                        WriteFloat(jOff + 4, jt.Position.Y);
                        WriteFloat(jOff + 8, jt.Position.Z);
                    }
                    else
                    {
                        WriteFloat(jOff, float.NaN);
                        WriteFloat(jOff + 4, float.NaN);
                        WriteFloat(jOff + 8, float.NaN);
                    }
                }
            }

            Buffer.BlockCopy(depth, 0, packet, OFF_DEPTH, W * H * 2);

            lock (Gate)
            {
                if (Client != null)
                {
                    try
                    {
                        Client.Write(packet, 0, packet.Length);
                    }
                    catch
                    {
                        try { Client.Close(); } catch { }
                        Client = null;
                        Console.WriteLine("Koneksi Python terputus.");
                    }
                }
            }
        }
    }
}